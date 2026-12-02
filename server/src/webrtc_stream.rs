use crate::{ffi, inference::BiometricEngine, AppState, UserTemplate};
use axum::{extract::State, http::StatusCode, Json};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::task;
use webrtc::{
    api::{media_engine::MediaEngine, APIBuilder},
    data_channel::RTCDataChannel,
    peer_connection::{
        configuration::RTCConfiguration, peer_connection_state::RTCPeerConnectionState,
        sdp::session_description::RTCSessionDescription,
    },
};

#[derive(Debug, Deserialize)]
pub struct SignalingOffer {
    pub session_id: String,
    pub offer_sdp: String,
}

#[derive(Serialize)]
pub struct SignalingAnswer {
    pub answer_sdp: String,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
pub enum PacketMode {
    Enroll,
    Verify,
}

#[derive(Debug, Deserialize)]
pub struct StreamBiometricPacket {
    pub frame_id: u64,
    pub mode: PacketMode,
    pub user_id: String,
    pub face_jpeg: Vec<u8>,
    pub fingerprint_raw: Vec<u8>,
    pub wasm_checked: bool,
}

#[derive(Debug, Serialize)]
pub struct StreamVerificationResult {
    pub frame_id: u64,
    pub action: String,
    pub success: bool,
    pub similarity: f32,
    pub cached: bool,
    pub error: Option<String>,
}

pub async fn handle_webrtc_signaling(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<SignalingOffer>,
) -> Result<Json<SignalingAnswer>, StatusCode> {
    let mut media_engine = MediaEngine::default();
    media_engine
        .register_default_codecs()
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    let api = APIBuilder::new().with_media_engine(media_engine).build();
    let peer_connection = Arc::new(
        api.new_peer_connection(RTCConfiguration::default())
            .await
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?,
    );

    let sid_clean = payload.session_id.clone();
    let st_clean = state.clone();
    peer_connection.on_peer_connection_state_change(Box::new(move |s: RTCPeerConnectionState| {
        let sid = sid_clean.clone();
        let st = st_clean.clone();
        Box::pin(async move {
            if matches!(
                s,
                RTCPeerConnectionState::Disconnected
                    | RTCPeerConnectionState::Failed
                    | RTCPeerConnectionState::Closed
            ) {
                st.peers.remove(&sid);
            }
        })
    }));

    let state_dc = state.clone();
    peer_connection.on_data_channel(Box::new(move |dc: Arc<RTCDataChannel>| {
        let st = state_dc.clone();
        Box::pin(async move {
            let dc_sender = dc.clone();
            dc.on_message(Box::new(move |msg| {
                let st_inner = st.clone();
                let dc_reply = dc_sender.clone();
                let raw_data = msg.data.clone();

                Box::pin(async move {
                    let response = process_stream_frame(st_inner, raw_data).await;
                    if let Ok(encoded) = bincode::serialize(&response) {
                        let _ = dc_reply.send(&Bytes::from(encoded)).await;
                    }
                })
            }));
        })
    }));

    let offer = RTCSessionDescription::offer(payload.offer_sdp)
        .map_err(|_| StatusCode::BAD_REQUEST)?;
    peer_connection
        .set_remote_description(offer)
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    let answer = peer_connection
        .create_answer(None)
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    peer_connection
        .set_local_description(answer.clone())
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    state.peers.insert(payload.session_id, peer_connection);

    Ok(Json(SignalingAnswer {
        answer_sdp: answer.sdp,
    }))
}

async fn process_stream_frame(state: Arc<AppState>, raw_bytes: Bytes) -> StreamVerificationResult {
    let packet: StreamBiometricPacket = match bincode::deserialize(&raw_bytes) {
        Ok(p) => p,
        Err(e) => {
            return StreamVerificationResult {
                frame_id: 0,
                action: "rejected".into(),
                success: false,
                similarity: 0.0,
                cached: false,
                error: Some(format!("Ошибка пакета: {}", e)),
            };
        }
    };

    if packet.mode == PacketMode::Verify && !state.templates.contains_key(&packet.user_id) {
        return StreamVerificationResult {
            frame_id: packet.frame_id,
            action: "rejected".into(),
            success: false,
            similarity: 0.0,
            cached: false,
            error: Some(format!(
                "Пользователь '{}' не зарегистрирован (выполните Enrollment)",
                packet.user_id
            )),
        };
    }

    let mut hasher = Sha256::new();
    hasher.update(packet.user_id.as_bytes());
    hasher.update(&packet.face_jpeg);
    hasher.update(&packet.fingerprint_raw);
    let cache_key = hex::encode(hasher.finalize());

    if packet.mode == PacketMode::Verify {
        if let Some(cached_entry) = state.cache.get(&cache_key) {
            let (ok, sim) = *cached_entry;
            return StreamVerificationResult {
                frame_id: packet.frame_id,
                action: if ok { "verified".into() } else { "rejected".into() },
                success: ok,
                similarity: sim,
                cached: true,
                error: None,
            };
        }
    }

    let face_clone = packet.face_jpeg.clone();
    let fp_clone = packet.fingerprint_raw.clone();
    let skip_opencv = packet.wasm_checked;

    let (face_ok, fp_ok) = task::spawn_blocking(move || {
        if skip_opencv {
            (true, ffi::process_fingerprint(&fp_clone))
        } else {
            rayon::join(
                || ffi::process_face(&face_clone),
                || ffi::process_fingerprint(&fp_clone),
            )
        }
    })
    .await
    .unwrap_or((false, false));

    if !face_ok || !fp_ok {
        return StreamVerificationResult {
            frame_id: packet.frame_id,
            action: "rejected".into(),
            success: false,
            similarity: 0.0,
            cached: false,
            error: Some("Кадр не прошел первичную проверку FFI".into()),
        };
    }

    let state_infer = state.clone();
    let face_for_nn = packet.face_jpeg.clone();
    let fp_for_nn = packet.fingerprint_raw.clone();

    let features_res = task::spawn_blocking(move || {
        state_infer.engine.extract_features(&face_for_nn, &fp_for_nn)
    })
    .await
    .unwrap_or_else(|_| Err(anyhow::anyhow!("Ошибка потока инференса")));

    let (face_conf, current_embedding) = match features_res {
        Ok(res) => res,
        Err(e) => {
            return StreamVerificationResult {
                frame_id: packet.frame_id,
                action: "rejected".into(),
                success: false,
                similarity: 0.0,
                cached: false,
                error: Some(e.to_string()),
            };
        }
    };

    if face_conf < 0.80 {
        return StreamVerificationResult {
            frame_id: packet.frame_id,
            action: "rejected".into(),
            success: false,
            similarity: 0.0,
            cached: false,
            error: Some(format!("Низкая уверенность детекции лица: {:.2}", face_conf)),
        };
    }

    match packet.mode {
        PacketMode::Enroll => {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();

            let template = UserTemplate {
                fingerprint_embedding: current_embedding,
                reference_face_jpeg: packet.face_jpeg,
                registered_at_unix: now,
            };

            state.templates.insert(packet.user_id.clone(), template);
            state.cache.clear();

            let state_save = state.clone();
            let save_res = task::spawn_blocking(move || {
                state_save.storage.save_from_map(&state_save.templates)
            })
            .await
            .unwrap_or_else(|e| Err(anyhow::anyhow!("Ошибка потока записи: {}", e)));

            if let Err(e) = save_res {
                eprintln!("[Storage] Ошибка сохранения профиля на диск: {}", e);
                return StreamVerificationResult {
                    frame_id: packet.frame_id,
                    action: "rejected".into(),
                    success: false,
                    similarity: 0.0,
                    cached: false,
                    error: Some("Не удалось сохранить профиль на диск".into()),
                };
            }

            println!(
                "[Enrollment] Профиль '{}' сохранен в RAM и на диск",
                packet.user_id
            );

            StreamVerificationResult {
                frame_id: packet.frame_id,
                action: "enrolled".into(),
                success: true,
                similarity: 1.0,
                cached: false,
                error: None,
            }
        }

        PacketMode::Verify => {
            let Some(stored_template) = state.templates.get(&packet.user_id) else {
                return StreamVerificationResult {
                    frame_id: packet.frame_id,
                    action: "rejected".into(),
                    success: false,
                    similarity: 0.0,
                    cached: false,
                    error: Some("Шаблон не найден".into()),
                };
            };

            let similarity = BiometricEngine::cosine_similarity(
                &stored_template.fingerprint_embedding,
                &current_embedding,
            );

            let is_match = similarity >= 0.82;
            state.cache.insert(cache_key, (is_match, similarity));

            StreamVerificationResult {
                frame_id: packet.frame_id,
                action: if is_match { "verified".into() } else { "rejected".into() },
                success: is_match,
                similarity,
                cached: false,
                error: None,
            }
        }
    }
}
