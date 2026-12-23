// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Checks on `tools` declared inside Chat messages, which the typed messages
//! do not keep: Kimi-K3.1-Pro accepts them only on a system message with empty
//! content, and refuses them elsewhere rather than dropping them.

use serde::Deserialize;
use serde::de::IgnoredAny;
use serde_json::Value;

/// Checks on tool-declaring Chat messages; see the module docs.
pub struct MessageTools;

/// A Chat request body, read only as far as needed to see message tools.
#[derive(Deserialize)]
struct ToolsProbe {
    #[serde(default)]
    messages: Vec<MessageProbe>,
}

#[derive(Deserialize)]
struct MessageProbe {
    #[serde(default)]
    tools: Option<IgnoredAny>,
}

impl MessageTools {
    /// The role that may declare tools.
    const ROLE_SYSTEM: &str = "system";

    /// Check the tools declared in a raw Chat request body's messages.
    ///
    /// # Errors
    ///
    /// The client-facing message for the first message that declares tools
    /// but is not a system message, or is a system message with content.
    pub fn check(body: &[u8]) -> Result<(), String> {
        let is_declaring = serde_json::from_slice::<ToolsProbe>(body)
            .is_ok_and(|probe| probe.messages.iter().any(|message| message.tools.is_some()));
        if !is_declaring {
            return Ok(());
        }
        let Ok(request) = serde_json::from_slice::<Value>(body) else {
            return Ok(());
        };
        let Some(list_messages) = request.get("messages").and_then(Value::as_array) else {
            return Ok(());
        };
        for (index, message) in list_messages.iter().enumerate() {
            if message.get("tools").is_none_or(Value::is_null) {
                continue;
            }
            let role = message
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if role != Self::ROLE_SYSTEM {
                return Err(format!(
                    "messages[{index}]: tools may only be declared in a system message (got role '{role}')."
                ));
            }
            if !Self::is_empty_content(message.get("content")) {
                return Err(format!(
                    "messages[{index}]: a system message that declares tools must have empty content."
                ));
            }
        }
        Ok(())
    }

    /// Whether a message's content is absent, null, an empty string or no parts.
    fn is_empty_content(content: Option<&Value>) -> bool {
        match content {
            None | Some(Value::Null) => true,
            Some(Value::String(text)) => text.is_empty(),
            Some(Value::Array(list_parts)) => list_parts.is_empty(),
            Some(_) => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn check(messages: Value) -> Result<(), String> {
        MessageTools::check(
            json!({"model": "m", "messages": messages})
                .to_string()
                .as_bytes(),
        )
    }

    #[test]
    fn messages_without_tools_pass() {
        assert_eq!(check(json!([{"role": "user", "content": "hi"}])), Ok(()));
        assert_eq!(
            check(json!([{"role": "user", "content": "hi", "tools": null}])),
            Ok(())
        );
        assert_eq!(MessageTools::check(b"not json"), Ok(()));
    }

    #[test]
    fn an_empty_system_message_may_declare_tools() {
        let tools = json!([{"type": "function", "function": {"name": "f"}}]);
        assert_eq!(
            check(json!([{"role": "system", "content": "", "tools": tools}])),
            Ok(())
        );
        assert_eq!(check(json!([{"role": "system", "tools": tools}])), Ok(()));
    }

    #[test]
    fn tools_elsewhere_are_refused() {
        let tools = json!([{"type": "function", "function": {"name": "f"}}]);
        assert_eq!(
            check(json!([
                {"role": "system", "content": "", "tools": tools},
                {"role": "user", "content": "hi", "tools": tools},
            ])),
            Err(
                "messages[1]: tools may only be declared in a system message (got role 'user')."
                    .to_string()
            )
        );
        assert_eq!(
            check(json!([{"role": "system", "content": "be brief", "tools": tools}])),
            Err(
                "messages[0]: a system message that declares tools must have empty content."
                    .to_string()
            )
        );
    }
}
