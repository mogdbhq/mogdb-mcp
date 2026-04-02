mod client;
mod server;

use rmcp::{ServiceExt, service::RunningService, transport::stdio};
use server::MogDbMcp;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Log to stderr — stdout is reserved for MCP protocol messages.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("mogdb_mcp=info".parse()?),
        )
        .init();

    tracing::info!(
        agent_id = %std::env::var("MOGDB_AGENT_ID").unwrap_or_else(|_| "mcp-agent".into()),
        user_id  = %std::env::var("MOGDB_USER_ID").unwrap_or_else(|_| "default-user".into()),
        url      = %std::env::var("MOGDB_URL").unwrap_or_else(|_| "http://localhost:3000".into()),
        "mogdb-mcp starting"
    );

    let service: RunningService<_, _> = MogDbMcp::new(client::MogDbClient::from_env())
        .serve(stdio())
        .await?;
    service.waiting().await?;

    Ok(())
}
