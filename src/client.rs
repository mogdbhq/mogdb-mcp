/// HTTP client that talks to the MogDB REST API.
use anyhow::{Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};

#[derive(Clone)]
pub struct MogDbClient {
    pub http: Client,
    pub base_url: String,
    pub api_key: String,
    pub agent_id: String,
    pub user_id: String,
}

// ---------------------------------------------------------------------------
// Response types — mirrors the mogdb API response shapes
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, Serialize)]
pub struct StoreResponse {
    pub id: String,
    pub importance: f64,
    pub conflicts_invalidated: u64,
    pub entities_touched: Vec<String>,
    pub quarantined: bool,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct SearchHit {
    pub id: String,
    pub content: String,
    /// "Episodic" | "Semantic" | "Procedural" | "Working"
    pub kind: serde_json::Value,
    pub importance: f64,
    pub strength: f64,
    pub score: f64,
    #[serde(default)]
    pub entity_refs: Vec<String>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct MemoryRecord {
    pub id: String,
    pub content: String,
    pub kind: serde_json::Value,
    pub importance: f64,
    pub strength: f64,
    #[serde(default)]
    pub entity_refs: Vec<String>,
    pub t_created: String,
    pub t_valid: String,
    pub t_invalid: Option<String>,
    pub t_expired: Option<String>,
    pub quarantined: bool,
}

// ---------------------------------------------------------------------------
// Client impl
// ---------------------------------------------------------------------------

impl MogDbClient {
    pub fn new(
        base_url: String,
        api_key: String,
        agent_id: String,
        user_id: String,
    ) -> Self {
        Self {
            http: Client::new(),
            base_url,
            api_key,
            agent_id,
            user_id,
        }
    }

    pub fn from_env() -> Self {
        Self::new(
            std::env::var("MOGDB_URL")
                .unwrap_or_else(|_| "http://localhost:3000".to_string()),
            std::env::var("MOGDB_API_KEY").unwrap_or_default(),
            std::env::var("MOGDB_AGENT_ID")
                .unwrap_or_else(|_| "mcp-agent".to_string()),
            std::env::var("MOGDB_USER_ID")
                .unwrap_or_else(|_| "default-user".to_string()),
        )
    }

    /// Store a new memory.
    pub async fn store(
        &self,
        content: &str,
        kind: Option<&str>,
        source_trust: Option<&str>,
        session_id: Option<&str>,
    ) -> Result<StoreResponse> {
        let body = serde_json::json!({
            "agent_id": self.agent_id,
            "user_id": self.user_id,
            "content": content,
            "kind": kind.unwrap_or("episodic"),
            "source_trust": source_trust.unwrap_or("agent"),
            "session_id": session_id,
        });

        self.http
            .post(format!("{}/memories", self.base_url))
            .header("X-Api-Key", &self.api_key)
            .json(&body)
            .send()
            .await
            .context("POST /memories request failed")?
            .error_for_status()
            .context("POST /memories returned error status")?
            .json::<StoreResponse>()
            .await
            .context("failed to parse store response")
    }

    /// Hybrid search across memories.
    pub async fn search(
        &self,
        query: &str,
        limit: Option<i32>,
        kind: Option<&str>,
        min_strength: Option<f64>,
    ) -> Result<Vec<SearchHit>> {
        let mut req = self
            .http
            .get(format!("{}/memories/search", self.base_url))
            .header("X-Api-Key", &self.api_key)
            .query(&[
                ("agent_id", self.agent_id.as_str()),
                ("user_id", self.user_id.as_str()),
                ("q", query),
            ]);

        if let Some(l) = limit {
            req = req.query(&[("limit", l.to_string().as_str())]);
        }
        if let Some(k) = kind {
            req = req.query(&[("kind", k)]);
        }
        if let Some(s) = min_strength {
            req = req.query(&[("min_strength", s.to_string().as_str())]);
        }

        req.send()
            .await
            .context("GET /memories/search request failed")?
            .error_for_status()
            .context("GET /memories/search returned error status")?
            .json::<Vec<SearchHit>>()
            .await
            .context("failed to parse search response")
    }

    /// Fetch a single memory by ID.
    pub async fn get(&self, id: &str) -> Result<MemoryRecord> {
        self.http
            .get(format!("{}/memories/{}", self.base_url, id))
            .header("X-Api-Key", &self.api_key)
            .query(&[("agent_id", self.agent_id.as_str())])
            .send()
            .await
            .context("GET /memories/:id request failed")?
            .error_for_status()
            .context("GET /memories/:id returned error status")?
            .json::<MemoryRecord>()
            .await
            .context("failed to parse memory record")
    }

    /// Expire (soft-delete) a memory by ID.
    pub async fn forget(&self, id: &str) -> Result<()> {
        self.http
            .delete(format!("{}/memories/{}", self.base_url, id))
            .header("X-Api-Key", &self.api_key)
            .query(&[("agent_id", self.agent_id.as_str())])
            .send()
            .await
            .context("DELETE /memories/:id request failed")?
            .error_for_status()
            .context("DELETE /memories/:id returned error status")?;
        Ok(())
    }
}
