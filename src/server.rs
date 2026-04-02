/// MCP server — exposes MogDB memory tools to any MCP-compatible agent.
use std::sync::Arc;

use rmcp::{
    ErrorData as McpError,
    ServerHandler,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::*,
    schemars, tool, tool_router,
};
use serde::Deserialize;

use crate::client::MogDbClient;

// ---------------------------------------------------------------------------
// Server struct
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct MogDbMcp {
    client: Arc<MogDbClient>,
    #[allow(dead_code)]
    tool_router: ToolRouter<MogDbMcp>,
}

// ---------------------------------------------------------------------------
// Tool parameter types
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct StoreParams {
    /// The text content to store as a memory.
    pub content: String,
    /// Memory type: "episodic" (default), "semantic", "procedural", or "working".
    #[serde(default)]
    pub kind: Option<String>,
    /// Trust level: "agent" (default), "user", "system", or "external".
    #[serde(default)]
    pub source_trust: Option<String>,
    /// Optional session identifier to group related memories.
    #[serde(default)]
    pub session_id: Option<String>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct SearchParams {
    /// Natural language query to search for relevant memories.
    pub query: String,
    /// Maximum number of results to return (default: 10, max: 50).
    #[serde(default)]
    pub limit: Option<i32>,
    /// Filter by kind: "episodic", "semantic", "procedural", or "working".
    #[serde(default)]
    pub kind: Option<String>,
    /// Minimum decay strength 0.0–1.0. Use 0.3 to filter out heavily decayed memories.
    #[serde(default)]
    pub min_strength: Option<f64>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct GetParams {
    /// The UUID of the memory to retrieve.
    pub id: String,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct ForgetParams {
    /// The UUID of the memory to expire (soft-delete).
    pub id: String,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct ContextParams {
    /// Topic or question to focus the context retrieval. Leave empty for recent memories.
    #[serde(default)]
    pub topic: Option<String>,
    /// Number of memories to include (default: 15, max: 30).
    #[serde(default)]
    pub limit: Option<i32>,
}

// ---------------------------------------------------------------------------
// Tool implementations
// ---------------------------------------------------------------------------

#[tool_router]
impl MogDbMcp {
    pub fn new(client: MogDbClient) -> Self {
        Self {
            client: Arc::new(client),
            tool_router: Self::tool_router(),
        }
    }

    #[tool(description = "Store a new memory about the user, their preferences, decisions, or facts learned during a conversation. Memories are automatically scored, conflict-checked, and linked to entities. Prefer 'semantic' kind for facts/preferences, 'episodic' for events, 'procedural' for workflows, 'working' for session notes.")]
    async fn memory_store(
        &self,
        Parameters(p): Parameters<StoreParams>,
    ) -> Result<CallToolResult, McpError> {
        match self
            .client
            .store(
                &p.content,
                p.kind.as_deref(),
                p.source_trust.as_deref(),
                p.session_id.as_deref(),
            )
            .await
        {
            Ok(resp) => {
                let mut lines = vec![
                    format!("Stored memory `{}`", resp.id),
                    format!("importance: {:.0}%", resp.importance * 100.0),
                ];
                if resp.conflicts_invalidated > 0 {
                    lines.push(format!(
                        "invalidated {} conflicting memor{}",
                        resp.conflicts_invalidated,
                        if resp.conflicts_invalidated == 1 { "y" } else { "ies" }
                    ));
                }
                if !resp.entities_touched.is_empty() {
                    lines.push(format!("entities: {}", resp.entities_touched.join(", ")));
                }
                if resp.quarantined {
                    lines.push("quarantined (external source)".to_string());
                }
                Ok(CallToolResult::success(vec![Content::text(
                    lines.join("\n"),
                )]))
            }
            Err(e) => Ok(CallToolResult::error(vec![Content::text(format!(
                "Failed to store memory: {e}"
            ))])),
        }
    }

    #[tool(description = "Search the memory store using a natural language query. Uses hybrid full-text + vector similarity search with temporal decay weighting. Returns memories ranked by relevance. Use this to recall user preferences, past decisions, facts, or anything previously stored.")]
    async fn memory_search(
        &self,
        Parameters(p): Parameters<SearchParams>,
    ) -> Result<CallToolResult, McpError> {
        let limit = p.limit.unwrap_or(10).min(50);
        match self
            .client
            .search(&p.query, Some(limit), p.kind.as_deref(), p.min_strength)
            .await
        {
            Ok(hits) if hits.is_empty() => Ok(CallToolResult::success(vec![Content::text(
                "No memories found matching that query.",
            )])),
            Ok(hits) => {
                let mut out = format!(
                    "Found {} memor{}:\n\n",
                    hits.len(),
                    if hits.len() == 1 { "y" } else { "ies" }
                );
                for (i, h) in hits.iter().enumerate() {
                    let kind_str = h.kind.as_str().unwrap_or("unknown");
                    out.push_str(&format!(
                        "{}. [{}] {} (score: {:.2}, strength: {:.0}%)\n   id: {}\n",
                        i + 1,
                        kind_str,
                        h.content,
                        h.score,
                        h.strength * 100.0,
                        h.id
                    ));
                    if !h.entity_refs.is_empty() {
                        out.push_str(&format!("   entities: {}\n", h.entity_refs.join(", ")));
                    }
                    out.push('\n');
                }
                Ok(CallToolResult::success(vec![Content::text(
                    out.trim_end().to_string(),
                )]))
            }
            Err(e) => Ok(CallToolResult::error(vec![Content::text(format!(
                "Search failed: {e}"
            ))])),
        }
    }

    #[tool(description = "Retrieve memory context for the current user. Call this at the start of a session or when you need background on the user. Optionally pass a topic to focus the retrieval. Returns memories grouped by type (facts, workflows, events).")]
    async fn memory_context(
        &self,
        Parameters(p): Parameters<ContextParams>,
    ) -> Result<CallToolResult, McpError> {
        let query = p
            .topic
            .as_deref()
            .unwrap_or("user preferences background context");
        let limit = p.limit.unwrap_or(15).min(30);

        match self.client.search(query, Some(limit), None, Some(0.1)).await {
            Ok(hits) if hits.is_empty() => Ok(CallToolResult::success(vec![Content::text(
                "No memories found for this user yet.",
            )])),
            Ok(hits) => {
                let mut out = String::from("## User Memory Context\n\n");

                let mut episodic = vec![];
                let mut semantic = vec![];
                let mut procedural = vec![];
                let mut other = vec![];

                for h in &hits {
                    match h.kind.as_str().unwrap_or("") {
                        "Episodic" | "episodic" => episodic.push(h),
                        "Semantic" | "semantic" => semantic.push(h),
                        "Procedural" | "procedural" => procedural.push(h),
                        _ => other.push(h),
                    }
                }

                let sections: &[(&str, &Vec<&crate::client::SearchHit>)] = &[
                    ("Facts & Preferences", &semantic),
                    ("Workflows & Patterns", &procedural),
                    ("Recent Events", &episodic),
                    ("Other", &other),
                ];

                for (title, items) in sections {
                    if items.is_empty() {
                        continue;
                    }
                    out.push_str(&format!("### {title}\n"));
                    for h in *items {
                        out.push_str(&format!(
                            "- {} (strength: {:.0}%)\n",
                            h.content,
                            h.strength * 100.0
                        ));
                    }
                    out.push('\n');
                }

                Ok(CallToolResult::success(vec![Content::text(
                    out.trim_end().to_string(),
                )]))
            }
            Err(e) => Ok(CallToolResult::error(vec![Content::text(format!(
                "Context retrieval failed: {e}"
            ))])),
        }
    }

    #[tool(description = "Retrieve a specific memory record by its UUID. Useful when you have an ID from a previous search result and want the full details including timestamps and entity references.")]
    async fn memory_get(
        &self,
        Parameters(p): Parameters<GetParams>,
    ) -> Result<CallToolResult, McpError> {
        match self.client.get(&p.id).await {
            Ok(record) => {
                let json = serde_json::to_string_pretty(&record)
                    .unwrap_or_else(|e| format!("serialization error: {e}"));
                Ok(CallToolResult::success(vec![Content::text(json)]))
            }
            Err(e) => Ok(CallToolResult::error(vec![Content::text(format!(
                "Failed to get memory: {e}"
            ))])),
        }
    }

    #[tool(description = "Expire a memory by its UUID. Use this when a memory is outdated, incorrect, or the user has asked for it to be removed. The memory is soft-deleted — removed from search results but preserved in the audit trail.")]
    async fn memory_forget(
        &self,
        Parameters(p): Parameters<ForgetParams>,
    ) -> Result<CallToolResult, McpError> {
        match self.client.forget(&p.id).await {
            Ok(()) => Ok(CallToolResult::success(vec![Content::text(format!(
                "Memory `{}` has been expired.",
                p.id
            ))])),
            Err(e) => Ok(CallToolResult::error(vec![Content::text(format!(
                "Failed to forget memory: {e}"
            ))])),
        }
    }
}

// ---------------------------------------------------------------------------
// ServerHandler — capabilities and identity
// ---------------------------------------------------------------------------

impl ServerHandler for MogDbMcp {
    fn get_info(&self) -> ServerInfo {
        ServerInfo::new(ServerCapabilities::builder().enable_tools().build())
            .with_instructions(
                "MogDB gives you persistent, decay-aware memory across conversations. \
                Call memory_context at the start of a session to load what you know about the user. \
                Call memory_store after learning something new or significant. \
                Call memory_search when you need to recall a specific fact. \
                Call memory_forget when the user asks you to remove something.",
            )
    }
}
