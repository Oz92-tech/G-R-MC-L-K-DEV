//! `retail-vision-v2` — Single lightweight native Rust binary serving REST, WebSocket, MJPEG, Sensor Hub & Static UI.

mod db;
mod pipeline_runner;
mod routes;
mod state;

use std::path::PathBuf;

use axum::extract::DefaultBodyLimit;
use tower_http::cors::{Any, CorsLayer};
use tower_http::services::{ServeDir, ServeFile};
use tracing::info;

use crate::state::AppState;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,ort=warn".into()),
        )
        .init();

    let base_dir = std::env::var("RETAIL_VISION_BASE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

    let state = AppState::new(base_dir.clone())?;
    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(8080);

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let media_service = ServeDir::new(&state.processed_dir);
    let raw_media_service = ServeDir::new(&state.raw_dir);
    let web_index = state.web_dist_dir.join("index.html");
    let spa_service = ServeDir::new(&state.web_dist_dir)
        .not_found_service(ServeFile::new(web_index));

    let app = routes::build_api_router()
        .nest_service("/media", media_service)
        .nest_service("/raw-media", raw_media_service)
        .fallback_service(spa_service)
        .layer(DefaultBodyLimit::max(4 * 1024 * 1024 * 1024)) // 4 GB streaming video upload limit
        .layer(cors)
        .with_state(state.clone());

    let bind_addr = format!("127.0.0.1:{}", port);
    info!(
        "Retail Vision AI v2 (Rust Engine) listening on http://{} (RAM: {:.1} MB, Model: {})",
        bind_addr,
        state.process_ram_mb(),
        state.detector.model_label()
    );

    let listener = tokio::net::TcpListener::bind(&bind_addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
