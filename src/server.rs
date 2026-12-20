use crate::model::{GenerateRequest, GenerateResponse, ToyByteLm};
use crate::neural::{NeuralGenerateRequest, NeuralGenerateResponse, TinyByteNeuralLm};
use crate::transformer::TinyByteTransformer;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Serialize;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use tower_http::cors::CorsLayer;

#[derive(Clone)]
struct AppState {
    model: Arc<ToyByteLm>,
    neural: Option<Arc<TinyByteNeuralLm>>,
    transformer: Option<Arc<TinyByteTransformer>>,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    model: &'static str,
    neural_checkpoint_loaded: bool,
    neural_context: Option<usize>,
    neural_dim: Option<usize>,
    transformer_checkpoint_loaded: bool,
    transformer_context: Option<usize>,
    transformer_dim: Option<usize>,
}

pub async fn serve(addr: SocketAddr, checkpoint: PathBuf) -> anyhow::Result<()> {
    let neural = match TinyByteNeuralLm::load(&checkpoint) {
        Ok(model) => Some(Arc::new(model)),
        Err(_) => None,
    };
    let transformer_path = checkpoint.with_file_name("tiny-byte-transformer.json");
    let transformer = match TinyByteTransformer::load(&transformer_path) {
        Ok(model) => Some(Arc::new(model)),
        Err(_) => None,
    };
    let state = AppState {
        model: Arc::new(ToyByteLm::default_trained()),
        neural,
        transformer,
    };
    let app = Router::new()
        .route("/", get(index))
        .route("/app.js", get(app_js))
        .route("/styles.css", get(styles_css))
        .route("/favicon.ico", get(favicon))
        .route("/health", get(health))
        .route("/generate", post(generate))
        .route("/neural/generate", post(generate_neural))
        .route("/transformer/generate", post(generate_transformer))
        .layer(CorsLayer::permissive())
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    println!("FastBLT UI: http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}

async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        model: "toy-byte-ngram-with-verified-speculation",
        neural_checkpoint_loaded: state.neural.is_some(),
        neural_context: state.neural.as_ref().map(|model| model.config.context),
        neural_dim: state.neural.as_ref().map(|model| model.config.dim),
        transformer_checkpoint_loaded: state.transformer.is_some(),
        transformer_context: state.transformer.as_ref().map(|model| model.config.context),
        transformer_dim: state.transformer.as_ref().map(|model| model.config.dim),
    })
}

async fn generate(
    State(state): State<AppState>,
    Json(request): Json<GenerateRequest>,
) -> Json<GenerateResponse> {
    Json(state.model.generate(request))
}

async fn generate_neural(
    State(state): State<AppState>,
    Json(request): Json<NeuralGenerateRequest>,
) -> Result<Json<NeuralGenerateResponse>, StatusCode> {
    let Some(model) = state.neural.as_ref() else {
        return Err(StatusCode::PRECONDITION_REQUIRED);
    };
    Ok(Json(model.generate(request, true)))
}

async fn generate_transformer(
    State(state): State<AppState>,
    Json(request): Json<NeuralGenerateRequest>,
) -> Result<Json<NeuralGenerateResponse>, StatusCode> {
    let Some(model) = state.transformer.as_ref() else {
        return Err(StatusCode::PRECONDITION_REQUIRED);
    };
    Ok(Json(NeuralGenerateResponse {
        prompt: request.prompt.clone(),
        output: model.generate(&request.prompt, request.max_bytes),
        model: "tiny-byte-transformer",
        context: model.config.context,
        dim: model.config.dim,
        checkpoint_loaded: true,
    }))
}

async fn index() -> Html<&'static str> {
    Html(include_str!("../ui/index.html"))
}

async fn favicon() -> StatusCode {
    StatusCode::NO_CONTENT
}

async fn app_js() -> Response {
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            "application/javascript; charset=utf-8",
        )],
        include_str!("../ui/app.js"),
    )
        .into_response()
}

async fn styles_css() -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/css; charset=utf-8")],
        include_str!("../ui/styles.css"),
    )
        .into_response()
}
