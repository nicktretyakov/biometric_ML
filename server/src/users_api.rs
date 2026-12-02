use crate::AppState;
use axum::{
    extract::{Path, State},
    http::StatusCode,
    Json,
};
use serde::Serialize;
use std::sync::Arc;
use tokio::task;

#[derive(Serialize)]
pub struct UserSummary {
    pub user_id: String,
    pub registered_at_unix: u64,
    pub face_image_bytes: usize,
}

#[derive(Serialize)]
pub struct UsersListResponse {
    pub total: usize,
    pub users: Vec<UserSummary>,
}

#[derive(Serialize)]
pub struct DeleteUserResponse {
    pub deleted: bool,
    pub user_id: String,
    pub message: String,
}

pub async fn list_users(State(state): State<Arc<AppState>>) -> Json<UsersListResponse> {
    let mut users: Vec<UserSummary> = state
        .templates
        .iter()
        .map(|entry| UserSummary {
            user_id: entry.key().clone(),
            registered_at_unix: entry.value().registered_at_unix,
            face_image_bytes: entry.value().reference_face_jpeg.len(),
        })
        .collect();

    users.sort_by(|a, b| b.registered_at_unix.cmp(&a.registered_at_unix));

    Json(UsersListResponse {
        total: users.len(),
        users,
    })
}

pub async fn delete_user(
    State(state): State<Arc<AppState>>,
    Path(user_id): Path<String>,
) -> Result<Json<DeleteUserResponse>, (StatusCode, Json<DeleteUserResponse>)> {
    if state.templates.remove(&user_id).is_none() {
        return Err((
            StatusCode::NOT_FOUND,
            Json(DeleteUserResponse {
                deleted: false,
                user_id: user_id.clone(),
                message: format!("Пользователь '{}' не найден", user_id),
            }),
        ));
    }

    state.cache.clear();

    let state_save = state.clone();
    let save_res = task::spawn_blocking(move || {
        state_save.storage.save_from_map(&state_save.templates)
    })
    .await
    .map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(DeleteUserResponse {
                deleted: false,
                user_id: user_id.clone(),
                message: "Внутренняя ошибка потока записи на диск".into(),
            }),
        )
    })?;

    if let Err(e) = save_res {
        eprintln!("[Storage] Ошибка при обновлении файла после удаления: {}", e);
        return Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(DeleteUserResponse {
                deleted: false,
                user_id,
                message: format!("Профиль удален из памяти, но не сохранен на диск: {}", e),
            }),
        ));
    }

    println!("[Users API] Пользователь '{}' удален из базы и с диска", user_id);

    Ok(Json(DeleteUserResponse {
        deleted: true,
        user_id: user_id.clone(),
        message: format!("Пользователь '{}' успешно удален", user_id),
    }))
}
