// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Chat content parts that give a media URL as a bare string,
//! `{"type": "image_url", "image_url": "<url>"}`, read as
//! `{"image_url": {"url": "<url>"}}` (R16). The typed parts take only the
//! object form, so a request that fails to parse is rewritten and parsed again.

use serde_json::{Map, Value};

/// The bare-string media URL rewrite; see the module docs.
pub struct BareMediaUrls;

impl BareMediaUrls {
    /// Content part members that hold a media URL object.
    const LIST_MEDIA_KEYS: [&str; 2] = ["image_url", "video_url"];

    /// The request body with every bare-string media URL in its messages'
    /// content parts made an object, or `None` when it has none.
    pub fn normalize(body: &[u8]) -> Option<Vec<u8>> {
        let mut request = serde_json::from_slice::<Value>(body).ok()?;
        let list_messages = request.get_mut("messages")?.as_array_mut()?;
        let mut is_changed = false;
        for message in list_messages.iter_mut() {
            let Some(Value::Array(list_parts)) = message.get_mut("content") else {
                continue;
            };
            for part in list_parts.iter_mut().filter_map(Value::as_object_mut) {
                is_changed |= Self::normalize_part(part);
            }
        }
        if !is_changed {
            return None;
        }
        serde_json::to_vec(&request).ok()
    }

    /// Make the part's bare-string media URLs objects; whether any was.
    fn normalize_part(part: &mut Map<String, Value>) -> bool {
        let mut is_changed = false;
        for key in Self::LIST_MEDIA_KEYS {
            if let Some(media) = part.get_mut(key)
                && let Value::String(url) = media
            {
                let url = std::mem::take(url);
                let mut object = Map::new();
                object.insert("url".to_string(), Value::String(url));
                *media = Value::Object(object);
                is_changed = true;
            }
        }
        is_changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn bare_string_urls_become_objects() {
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "what is this"},
                {"type": "image_url", "image_url": "data:image/png;base64,AAAA"},
                {"type": "video_url", "video_url": "https://example.com/v.mp4"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            ]}],
        });
        let normalized = BareMediaUrls::normalize(body.to_string().as_bytes()).expect("rewritten");
        let value: Value = serde_json::from_slice(&normalized).expect("json");
        let list_parts = &value["messages"][0]["content"];
        assert_eq!(
            list_parts[1]["image_url"],
            json!({"url": "data:image/png;base64,AAAA"})
        );
        assert_eq!(
            list_parts[2]["video_url"],
            json!({"url": "https://example.com/v.mp4"})
        );
        assert_eq!(
            list_parts[3]["image_url"],
            json!({"url": "https://example.com/a.png"})
        );
    }

    #[test]
    fn requests_without_bare_urls_are_left_alone() {
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
        });
        assert!(BareMediaUrls::normalize(body.to_string().as_bytes()).is_none());
        assert!(BareMediaUrls::normalize(b"not json").is_none());
    }
}
