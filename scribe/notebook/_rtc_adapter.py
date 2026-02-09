"""
Real-Time Collaboration adapter for Scribe.

Encapsulates all YDoc/jupyter-collaboration interaction behind a clean interface.
When RTC dependencies are not installed or the document is not yet open in JupyterLab,
all methods return None/False so callers can fall back to file I/O.
"""

import uuid
from typing import Any, Optional

try:
    from jupyter_server_ydoc.app import YDocExtension

    RTC_AVAILABLE = True
except ImportError:
    RTC_AVAILABLE = False


class RTCAdapter:
    """Adapter for manipulating a live YNotebook via jupyter-collaboration.

    All public methods return None/False when RTC is unavailable or the document
    hasn't been opened by any client yet, allowing callers to fall back to file I/O.
    """

    def __init__(self, server_app, notebook_relative_path: str):
        self._server_app = server_app
        self._notebook_relative_path = notebook_relative_path
        self._ydoc_extension: Optional["YDocExtension"] = None
        self._ydoc = None  # The live YNotebook

    async def initialize(self) -> bool:
        """Try to obtain the YDocExtension from the server app.

        Returns True if the extension is available (document can be fetched lazily).
        """
        if not RTC_AVAILABLE:
            return False

        try:
            ext_point = self._server_app.extension_manager.extension_points.get(
                "jupyter_server_ydoc"
            )
            if ext_point is not None:
                self._ydoc_extension = ext_point.app
                return True
        except Exception as e:
            print(f"[RTC] Could not get YDocExtension: {e}")

        return False

    async def _ensure_document(self):
        """Lazily fetch the live YNotebook document.

        The room only exists after a WebSocket client (JupyterLab) opens the notebook,
        so we retry on each operation. Returns None if the room doesn't exist yet.
        """
        if self._ydoc is not None:
            return self._ydoc

        if self._ydoc_extension is None:
            return None

        try:
            doc = await self._ydoc_extension.get_document(
                path=self._notebook_relative_path,
                content_type="notebook",
                file_format="json",
                copy=False,
            )
            if doc is not None:
                self._ydoc = doc
                print(f"[RTC] Connected to live YNotebook for {self._notebook_relative_path}")
            return doc
        except Exception as e:
            # Room doesn't exist yet — user hasn't opened the notebook
            print(f"[RTC] Document not available yet: {e}")
            return None

    @property
    def is_connected(self) -> bool:
        """Whether we have a live connection to the YNotebook document."""
        return self._ydoc is not None

    async def append_code_cell(
        self,
        source: str,
        execution_count: Optional[int] = None,
        metadata: Optional[dict] = None,
    ) -> Optional[int]:
        """Append a code cell to the live notebook.

        Returns the cell index on success, None if RTC unavailable.
        """
        doc = await self._ensure_document()
        if doc is None:
            return None

        try:
            cell = {
                "id": str(uuid.uuid4()),
                "cell_type": "code",
                "source": source,
                "metadata": metadata or {},
                "outputs": [],
                "execution_count": execution_count,
            }
            doc.append_cell(cell)
            cell_index = doc.cell_number - 1
            return cell_index
        except Exception as e:
            print(f"[RTC] Failed to append code cell: {e}")
            return None

    async def append_markdown_cell(self, source: str) -> Optional[int]:
        """Append a markdown cell to the live notebook.

        Returns the cell index on success, None if RTC unavailable.
        """
        doc = await self._ensure_document()
        if doc is None:
            return None

        try:
            cell = {
                "id": str(uuid.uuid4()),
                "cell_type": "markdown",
                "source": source,
                "metadata": {},
            }
            doc.append_cell(cell)
            cell_index = doc.cell_number - 1
            return cell_index
        except Exception as e:
            print(f"[RTC] Failed to append markdown cell: {e}")
            return None

    async def append_cell_output(self, cell_index: int, output: dict) -> bool:
        """Append an output to an existing cell.

        Returns True on success, False if RTC unavailable or failed.
        """
        doc = await self._ensure_document()
        if doc is None:
            return False

        try:
            cell_data = doc.get_cell(cell_index)
            if cell_data is None:
                return False

            # Build the updated outputs list
            existing_outputs = cell_data.get("outputs", [])
            new_outputs = list(existing_outputs) + [output]

            # Use set_cell to replace the cell with updated outputs
            cell_data["outputs"] = new_outputs
            doc.set_cell(cell_index, cell_data)
            return True
        except Exception as e:
            print(f"[RTC] Failed to append cell output: {e}")
            return False

    async def update_cell_metadata(self, cell_index: int, key: str, value: Any) -> bool:
        """Update a single metadata key on a cell.

        Returns True on success, False if RTC unavailable or failed.
        """
        doc = await self._ensure_document()
        if doc is None:
            return False

        try:
            cell_data = doc.get_cell(cell_index)
            if cell_data is None:
                return False

            metadata = dict(cell_data.get("metadata", {}))
            metadata[key] = value
            cell_data["metadata"] = metadata
            doc.set_cell(cell_index, cell_data)
            return True
        except Exception as e:
            print(f"[RTC] Failed to update cell metadata: {e}")
            return False

    async def update_cell_source(self, cell_index: int, source: str, clear_outputs: bool = True) -> bool:
        """Update the source code of a cell.

        Args:
            cell_index: Index of the cell to update.
            source: New source code.
            clear_outputs: If True (default), clear outputs. Set False to preserve them.

        Returns True on success, False if RTC unavailable or failed.
        """
        doc = await self._ensure_document()
        if doc is None:
            return False

        try:
            cell_data = doc.get_cell(cell_index)
            if cell_data is None:
                return False

            cell_data["source"] = source
            if clear_outputs:
                cell_data["outputs"] = []
            doc.set_cell(cell_index, cell_data)
            return True
        except Exception as e:
            print(f"[RTC] Failed to update cell source: {e}")
            return False

    async def set_cell_execution_info(
        self,
        cell_index: int,
        execution_count: Optional[int] = None,
        status: Optional[str] = None,
        outputs: Optional[list] = None,
    ) -> bool:
        """Update execution-related info on a cell (count, status, outputs).

        Returns True on success, False if RTC unavailable or failed.
        """
        doc = await self._ensure_document()
        if doc is None:
            return False

        try:
            cell_data = doc.get_cell(cell_index)
            if cell_data is None:
                return False

            if execution_count is not None:
                cell_data["execution_count"] = execution_count
            if status is not None:
                metadata = dict(cell_data.get("metadata", {}))
                metadata["execution_status"] = status
                cell_data["metadata"] = metadata
            if outputs is not None:
                cell_data["outputs"] = outputs

            doc.set_cell(cell_index, cell_data)
            return True
        except Exception as e:
            print(f"[RTC] Failed to set cell execution info: {e}")
            return False

    async def get_code_cell_indices(self) -> Optional[list[tuple[int, dict]]]:
        """Get a list of (index, cell_data) for all code cells.

        Returns None if RTC unavailable.
        """
        doc = await self._ensure_document()
        if doc is None:
            return None

        try:
            result = []
            for i in range(doc.cell_number):
                cell = doc.get_cell(i)
                if cell and cell.get("cell_type") == "code":
                    result.append((i, cell))
            return result
        except Exception as e:
            print(f"[RTC] Failed to get code cell indices: {e}")
            return None
