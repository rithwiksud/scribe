"""Claude CLI provider implementation."""

import subprocess
import os

from scribe.providers.base import AICLIProvider


# Claude-specific settings
CLAUDE_COPILOT_SETTINGS = {
    "permissions": {
        "allow": [
            "mcp__scribe__start_new_session",
            "mcp__scribe__start_session_resume_notebook",
            "mcp__scribe__start_session_continue_notebook",
            "mcp__scribe__execute_code",
            "mcp__scribe__add_markdown",
            "mcp__scribe__edit_cell",
            "mcp__scribe__notebook_info",
            "mcp__scribe__shutdown_session",
        ]
    },
    "enableAllProjectMcpServers": True,
    "enabledMcpjsonServers": ["scribe"],
}

SCRIBE_SYSTEM_PROMPT = """\
You have a Scribe notebook session. A notebook is already open in the user's browser and they can see your changes in real-time.

IMPORTANT GUIDELINES:
- Do NOT call start_new_session — just use execute_code and add_markdown directly. The session_id will be filled in automatically.
- Prefer MANY SMALL cells over fewer large ones. Each logical step (import, data loading, transformation, visualization, etc.) should be its own cell. This gives the user real-time visibility into your progress.
- Add markdown cells BEFORE the code they describe, not after. Always add the markdown cell first, then add the code cell.
- Never combine unrelated operations in a single cell. If in doubt, split it.
- The user is watching the notebook live. Think of each cell as a step they can follow along with.
- If the user asks for the notebook link, name, or types /notebook, call the notebook_info tool. Print the FULL notebook_url and notebook_path with no truncation or ellipses — the user needs to be able to click the URL.
"""


class ClaudeProvider(AICLIProvider):
    """Claude CLI provider"""

    def get_provider_name(self) -> str:
        return "claude"

    def get_copilot_mcp_config(self, python_path: str) -> dict:
        config = {
            "mcpServers": {
                "scribe": {
                    "command": python_path,
                    "args": ["-m", "scribe.notebook.notebook_mcp_server"],
                    "env": {
                        # Location of notebook outputs - only include if set to avoid "null" string
                        **(
                            {}
                            if os.environ.get("NOTEBOOK_OUTPUT_DIR") is None
                            else {
                                "NOTEBOOK_OUTPUT_DIR": os.environ.get(
                                    "NOTEBOOK_OUTPUT_DIR"
                                )
                            }
                        )
                    },
                }
            }
        }

        return config

    def get_provider_display_name(self) -> str:
        return "Claude Code"

    def is_available(self) -> bool:
        try:
            result = subprocess.run(
                ["which", "claude"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return result.returncode == 0
        except (
            subprocess.CalledProcessError,
            FileNotFoundError,
            subprocess.TimeoutExpired,
        ):
            return False
