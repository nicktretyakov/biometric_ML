use axum::{
    routing::{delete, get, post},
    Router,
};
use dashmap::DashMap;
use std::sync::Arc;
use tokio::net::TcpListener;
use tower_http::cors::CorsLayer;
use webrtc::peer_connection::RTCPeerConnection;

mod ffi;
mod inference;
mod storage;
mod users_api;
mod webrtc_stream;

pub use storage::{TemplateStorage, UserTemplate};

pub struct AppState {
    pub cache: DashMap<String, (bool, f32)>,
    pub templates: DashMap<String, UserTemplate>,
    pub storage: TemplateStorage,
    pub engine: inference::BiometricEngine,
    pub peers: DashMap<String, Arc<RTCPeerConnection>>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let engine = inference::BiometricEngine::new(4)?;
    let storage = TemplateStorage::new("data/biometric_templates.bin");
    let templates = DashMap::new();

    storage.load_into_map(&templates)?;

    let shared_state = Arc::new(AppState {
        cache: DashMap::new(),
        templates,
        storage,
        engine,
        peers: DashMap::new(),
    });

    let app = Router::new()
        .route("/webrtc/offer", post(webrtc_stream::handle_webrtc_signaling))
        .route("/users", get(users_api::list_users))
        .route("/users/:id", delete(users_api::delete_user))
        .layer(CorsLayer::permissive())
        .with_state(shared_state);

    let listener = TcpListener::bind("0.0.0.0:3000").await?;
    println!("Biometric Server running on 0.0.0.0:3000");
    axum::serve(listener, app).await?;

    Ok(())
}
