use anyhow::Result;
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use serde_big_array::BigArray;
use std::{collections::HashMap, fs, path::Path};

#[derive(Clone, Serialize, Deserialize)]
pub struct UserTemplate {
    #[serde(with = "BigArray")]
    pub fingerprint_embedding: [f32; 128],
    pub reference_face_jpeg: Vec<u8>,
    pub registered_at_unix: u64,
}

pub struct TemplateStorage {
    file_path: String,
}

impl TemplateStorage {
    pub fn new(file_path: impl Into<String>) -> Self {
        Self {
            file_path: file_path.into(),
        }
    }

    pub fn load_into_map(&self, target_map: &DashMap<String, UserTemplate>) -> Result<usize> {
        let path = Path::new(&self.file_path);
        if !path.exists() {
            println!("[Storage] Файл '{}' не найден, начинаем с пустой базы.", self.file_path);
            return Ok(0);
        }

        let bytes = fs::read(path)?;
        if bytes.is_empty() {
            return Ok(0);
        }

        let snapshot: HashMap<String, UserTemplate> = bincode::deserialize(&bytes)?;
        let count = snapshot.len();

        for (user_id, template) in snapshot {
            target_map.insert(user_id, template);
        }

        println!("[Storage] Загружено {} профилей из '{}'", count, self.file_path);
        Ok(count)
    }

    pub fn save_from_map(&self, source_map: &DashMap<String, UserTemplate>) -> Result<()> {
        let snapshot: HashMap<String, UserTemplate> = source_map
            .iter()
            .map(|entry| (entry.key().clone(), entry.value().clone()))
            .collect();

        let encoded = bincode::serialize(&snapshot)?;

        if let Some(parent) = Path::new(&self.file_path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let tmp_path = format!("{}.tmp", self.file_path);
        fs::write(&tmp_path, &encoded)?;
        fs::rename(&tmp_path, &self.file_path)?;

        Ok(())
    }
}
