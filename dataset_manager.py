
"""MATRIQ Dataset Manager.

UCI is protected. Uploaded datasets are stored persistently in
data/matriq_uploads and remain available after Streamlit restarts.
"""

from io import BytesIO
from pathlib import Path
import hashlib
import json
import shutil

import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
UCI_PATH = DATA_DIR / "student-mat.csv"
UPLOADS_DIR = DATA_DIR / "matriq_uploads"

UCI_KEY = "uci_student_mat"
ACTIVE_KEY = "matriq_active_dataset"
UPLOADS_KEY = "matriq_uploaded_datasets"
SELECTOR_WIDGET_KEY = "matriq_dataset_selector_widget"


# =========================================================
# PERSISTENT STORAGE
# =========================================================

def _storage_folder(dataset_key):
    """Resolve a safe folder for an uploaded dataset."""
    if not dataset_key.startswith("upload_"):
        raise ValueError("Only uploaded datasets can be stored or deleted.")
    return UPLOADS_DIR / dataset_key


def _persist_dataset(dataset_key):
    """Save the current uploaded dataset and its metadata."""
    item = st.session_state[UPLOADS_KEY][dataset_key]
    folder = _storage_folder(dataset_key)
    folder.mkdir(parents=True, exist_ok=True)

    item["data"].to_csv(folder / "data.csv", index=False)

    metadata = {
        "label": item["label"],
        "filename": item.get("filename", "dataset.csv"),
    }

    (folder / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _load_persistent_uploads():
    """Load previously saved datasets when a Streamlit session starts."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    datasets = {}

    for folder in UPLOADS_DIR.iterdir():
        if not folder.is_dir() or not folder.name.startswith("upload_"):
            continue

        data_file = folder / "data.csv"
        metadata_file = folder / "metadata.json"

        if not data_file.is_file() or not metadata_file.is_file():
            continue

        try:
            metadata = json.loads(
                metadata_file.read_text(encoding="utf-8")
            )

            datasets[folder.name] = {
                "label": metadata.get(
                    "label", f"{folder.name} · uploaded"
                ),
                "filename": metadata.get("filename", "dataset.csv"),
                "data": pd.read_csv(data_file),
                "edit_version": 0,
            }

        except Exception:
            # Ignore incomplete entries rather than blocking MATRIQ.
            continue

    return datasets


def _delete_persistent_dataset(dataset_key):
    """Permanently remove one uploaded dataset from managed storage."""
    folder = _storage_folder(dataset_key)

    if folder.exists():
        shutil.rmtree(folder)


# =========================================================
# DATASET REGISTRY
# =========================================================

def initialize_datasets():
    if UPLOADS_KEY not in st.session_state:
        st.session_state[UPLOADS_KEY] = _load_persistent_uploads()

    if UCI_KEY not in st.session_state:
        if not UCI_PATH.exists():
            raise FileNotFoundError(
                f"UCI Mathematics dataset not found: {UCI_PATH}"
            )

        st.session_state[UCI_KEY] = pd.read_csv(UCI_PATH, sep=";")

    if ACTIVE_KEY not in st.session_state:
        st.session_state[ACTIVE_KEY] = UCI_KEY


def available_datasets():
    initialize_datasets()

    datasets = {
        UCI_KEY: "UCI Student Performance · Mathematics"
    }

    for key, item in st.session_state[UPLOADS_KEY].items():
        datasets[key] = item["label"]

    return datasets


def get_active_dataset():
    initialize_datasets()

    selected = st.session_state.get(ACTIVE_KEY, UCI_KEY)

    if selected == UCI_KEY:
        return (
            st.session_state[UCI_KEY].copy(),
            "UCI Student Performance · Mathematics",
        )

    item = st.session_state[UPLOADS_KEY].get(selected)

    if item is None:
        st.session_state[ACTIVE_KEY] = UCI_KEY
        return (
            st.session_state[UCI_KEY].copy(),
            "UCI Student Performance · Mathematics",
        )

    return item["data"].copy(), item["label"]


# =========================================================
# SHARED SELECTOR
# =========================================================

def _update_active_dataset_from_selector():
    selected = st.session_state.get(SELECTOR_WIDGET_KEY)

    if selected is not None:
        st.session_state[ACTIVE_KEY] = selected


def render_dataset_selector():
    options = available_datasets()
    keys = list(options)
    current = st.session_state.get(ACTIVE_KEY, UCI_KEY)

    if current not in keys:
        current = UCI_KEY
        st.session_state[ACTIVE_KEY] = UCI_KEY

    # Synchronize before creating the widget.
    if st.session_state.get(SELECTOR_WIDGET_KEY) != current:
        st.session_state[SELECTOR_WIDGET_KEY] = current

    st.selectbox(
        "Active dataset · used by this module",
        options=keys,
        format_func=lambda key: options[key],
        key=SELECTOR_WIDGET_KEY,
        on_change=_update_active_dataset_from_selector,
    )

    dataframe, label = get_active_dataset()

    st.caption(
        f"{label} · {len(dataframe):,} rows × "
        f"{len(dataframe.columns):,} columns"
    )


# =========================================================
# UPLOAD
# =========================================================

def _read_uploaded_file(uploaded_file):
    content = uploaded_file.getvalue()

    if uploaded_file.name.lower().endswith(".csv"):
        try:
            dataframe = pd.read_csv(
                BytesIO(content),
                sep=None,
                engine="python",
            )
        except Exception:
            dataframe = pd.read_csv(BytesIO(content))
    else:
        dataframe = pd.read_excel(BytesIO(content))

    if dataframe.empty:
        raise ValueError("The uploaded file contains no data rows.")

    return dataframe


def _register_upload(uploaded_file):
    content = uploaded_file.getvalue()
    dataframe = _read_uploaded_file(uploaded_file)

    digest = hashlib.sha256(content).hexdigest()[:12]
    dataset_key = f"upload_{digest}"

    if dataset_key in st.session_state[UPLOADS_KEY]:
        st.session_state[ACTIVE_KEY] = dataset_key
        return False, dataframe

    st.session_state[UPLOADS_KEY][dataset_key] = {
        "label": f"{Path(uploaded_file.name).stem} · uploaded",
        "filename": uploaded_file.name,
        "data": dataframe.copy(),
        "edit_version": 0,
    }

    _persist_dataset(dataset_key)
    st.session_state[ACTIVE_KEY] = dataset_key

    return True, dataframe



def _render_upload_controls():
    with st.container(key="matriq_upload_controls"):
        st.html("""
        <style>
        .st-key-matriq_upload_controls
        [data-testid="stFileUploader"] section {
            background: #101f39 !important;
            border: 1px solid #29415e !important;
            border-radius: 12px !important;
        }

        .st-key-matriq_upload_controls
        [data-testid="stFileUploaderDropzone"] {
            background: #101f39 !important;
            color: #dcecff !important;
        }

        .st-key-matriq_upload_controls
        [data-testid="stFileUploader"] p,
        .st-key-matriq_upload_controls
        [data-testid="stFileUploader"] span,
        .st-key-matriq_upload_controls
        [data-testid="stFileUploader"] small {
            color: #dcecff !important;
        }

        .st-key-matriq_upload_controls
        [data-testid="stFileUploader"] button {
            background: #102541 !important;
            color: #dcecff !important;
            border: 1px solid #087c9d !important;
        }

        .st-key-matriq_upload_controls
        [data-testid="stFileUploaderFile"] {
            background: #102541 !important;
            color: #dcecff !important;
        }

        .st-key-matriq_upload_controls
        [data-testid="stFileUploaderFile"] * {
            color: #dcecff !important;
        }
        </style>
        """)

        uploaded = st.file_uploader(
            "Choose a dataset (CSV or Excel)",
            type=["csv", "xlsx", "xls"],
            key="matriq_dataset_upload",
        )

        if uploaded is None:
            return

        try:
            is_new, dataframe = _register_upload(uploaded)

            if is_new:
                message = (
                    f"Dataset saved: {len(dataframe):,} rows × "
                    f"{len(dataframe.columns):,} columns."
                )
                heading = "DATASET SAVED"
                accent = "#20c9df"
            else:
                message = "This exact file is already saved in MATRIQ."
                heading = "DATASET ALREADY EXISTS"
                accent = "#20c9df"

            st.html(f"""
            <div style="
                background:#102541;
                border:1px solid #087c9d;
                border-left:4px solid {accent};
                border-radius:10px;
                padding:14px 18px;
                margin-top:12px;
                color:#dcecff;
                line-height:1.6;
            ">
                <strong style="color:#20c9df;">{heading}</strong>
                <p style="margin:5px 0 0 0;color:#dcecff;">
                    {message}
                </p>
            </div>
            """)

        except Exception as exc:
            st.error(f"Unable to upload or save this file: {exc}")



# =========================================================
# EDIT AND SAVE
# =========================================================

def _render_edit_uploaded_dataset(dataset_key):
    item = st.session_state[UPLOADS_KEY][dataset_key]
    version = item.get("edit_version", 0)

    st.caption(
        "Edit the table and click Save changes to store the updated "
        "dataset permanently."
    )

    with st.form(f"matriq_edit_form_{dataset_key}_{version}"):
        edited = st.data_editor(
            item["data"],
            key=f"matriq_editor_{dataset_key}_{version}",
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
        )

        save = st.form_submit_button(
            "Save changes",
            type="primary",
        )

    if save:
        item["data"] = edited.copy()
        item["edit_version"] = version + 1

        try:
            _persist_dataset(dataset_key)
            st.success("Changes saved permanently in MATRIQ.")
            st.rerun()
        except Exception as exc:
            st.error(f"Unable to save changes: {exc}")

    st.markdown("##### Rename a column")

    dataframe = item["data"]
    columns = list(dataframe.columns)

    if columns:
        selected_column = st.selectbox(
            "Column to rename",
            columns,
            key=f"matriq_rename_select_{dataset_key}",
        )

        new_name = st.text_input(
            "New column name",
            value=str(selected_column),
            key=f"matriq_rename_text_{dataset_key}",
        )

        if st.button(
            "Apply and save column name",
            key=f"matriq_rename_button_{dataset_key}",
        ):
            clean_name = new_name.strip()

            if not clean_name:
                st.error("Column name cannot be empty.")

            elif (
                clean_name != selected_column
                and clean_name in dataframe.columns
            ):
                st.error("A column with that name already exists.")

            elif clean_name != selected_column:
                item["data"] = dataframe.rename(
                    columns={selected_column: clean_name}
                )

                item["edit_version"] = (
                    item.get("edit_version", 0) + 1
                )

                try:
                    _persist_dataset(dataset_key)
                    st.success("Column name saved permanently.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Unable to save column name: {exc}")


# =========================================================
# REPLACE AND SAVE
# =========================================================

def _render_replace_uploaded_dataset(dataset_key):
    st.caption(
        "Upload a revised file to replace this dataset's stored contents. "
        "Other uploads and UCI remain unchanged."
    )

    replacement = st.file_uploader(
        "Choose replacement file",
        type=["csv", "xlsx", "xls"],
        key=f"matriq_replace_file_{dataset_key}",
    )

    if st.button(
        "Replace and save dataset",
        key=f"matriq_replace_button_{dataset_key}",
        disabled=replacement is None,
    ):
        try:
            dataframe = _read_uploaded_file(replacement)
            item = st.session_state[UPLOADS_KEY][dataset_key]

            item["data"] = dataframe.copy()
            item["filename"] = replacement.name
            item["label"] = (
                f"{Path(replacement.name).stem} · uploaded"
            )
            item["edit_version"] = (
                item.get("edit_version", 0) + 1
            )

            _persist_dataset(dataset_key)
            st.success("Replacement saved permanently in MATRIQ.")
            st.rerun()

        except Exception as exc:
            st.error(f"Unable to replace dataset: {exc}")


# =========================================================
# DOWNLOAD
# =========================================================

def _render_download_dataset(dataset_key):
    item = st.session_state[UPLOADS_KEY][dataset_key]

    filename = (
        Path(item.get("filename", "dataset.csv")).stem
        + "_matriq.csv"
    )

    st.download_button(
        "Download dataset as CSV",
        data=item["data"].to_csv(index=False).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
        key=f"matriq_download_{dataset_key}",
    )


# =========================================================
# PERMANENT DELETE
# =========================================================


def _render_remove_uploaded_dataset(dataset_key):
    confirmed = st.checkbox(
        "I understand and want to permanently delete this dataset.",
        key=f"matriq_confirm_remove_{dataset_key}",
    )

    if st.button(
        "Delete permanently",
        key=f"matriq_remove_button_{dataset_key}",
        disabled=not confirmed,
    ):
        try:
            _delete_persistent_dataset(dataset_key)

            del st.session_state[UPLOADS_KEY][dataset_key]

            if st.session_state.get(ACTIVE_KEY) == dataset_key:
                st.session_state[ACTIVE_KEY] = UCI_KEY

            manager_key = "matriq_manage_upload_choice"

            if st.session_state.get(manager_key) == dataset_key:
                st.session_state.pop(manager_key, None)

            st.success("Dataset permanently deleted from MATRIQ.")
            st.rerun()

        except Exception as exc:
            st.error(f"Unable to delete dataset: {exc}")


# =========================================================
# MANAGEMENT PANEL
# =========================================================


def _render_manage_existing_uploads():
    uploads = st.session_state[UPLOADS_KEY]

    with st.container(key="matriq_upload_management"):
        st.html("""
        <style>
        .st-key-matriq_upload_management
        [data-testid="stExpander"] {
            background: #0b1830 !important;
            border: 1px solid #29415e !important;
            border-radius: 12px !important;
            overflow: hidden;
        }

        .st-key-matriq_upload_management
        [data-testid="stExpander"] summary {
            background: #101f39 !important;
            color: #e3efff !important;
        }

        .st-key-matriq_upload_management
        [data-testid="stExpander"] summary p,
        .st-key-matriq_upload_management
        [data-testid="stExpander"] summary span {
            color: #d6e5f8 !important;
        }

        .st-key-matriq_upload_management
        [data-testid="stExpander"] div[data-testid="stExpanderDetails"] {
            background: #0b1830 !important;
            color: #d6e5f8 !important;
        }

        .st-key-matriq_upload_management
        [data-testid="stDownloadButton"] button {
            background: #102541 !important;
            color: #dcecff !important;
            border: 1px solid #087c9d !important;
            border-radius: 9px !important;
        }

        .st-key-matriq_upload_management
        [data-testid="stFileUploader"] section {
            background: #101f39 !important;
            border: 1px solid #29415e !important;
            color: #d6e5f8 !important;
        }

        .st-key-matriq_upload_management
        [data-testid="stFileUploader"] section * {
            color: #d6e5f8 !important;
        }

        .st-key-matriq_upload_management
        [data-testid="stCheckbox"] label {
            color: #d6e5f8 !important;
        }

        .st-key-matriq_upload_management
        [data-testid="stTextInput"] input {
            background: #101f39 !important;
            color: #e3efff !important;
        }
        </style>
        """)

        st.markdown("---")
        st.markdown("### Manage uploaded datasets")

        if not uploads:
            st.caption("No uploaded datasets are currently available.")
            return

        keys = list(uploads.keys())
        manage_key = "matriq_manage_upload_choice"

        if st.session_state.get(manage_key) not in keys:
            st.session_state[manage_key] = keys[0]

        selected_key = st.selectbox(
            "Choose an uploaded dataset to manage",
            options=keys,
            format_func=lambda key: uploads[key]["label"],
            key=manage_key,
        )

        item = uploads[selected_key]
        dataframe = item["data"]

        st.caption(
            f"File: {item.get('filename', 'Uploaded dataset')} · "
            f"{len(dataframe):,} rows × "
            f"{len(dataframe.columns):,} columns"
        )

        with st.expander("Edit dataset"):
            _render_edit_uploaded_dataset(selected_key)

        with st.expander("Replace dataset"):
            _render_replace_uploaded_dataset(selected_key)

        with st.expander("Download dataset"):
            _render_download_dataset(selected_key)

        with st.expander("Delete permanently"):
            st.html("""
            <div style="
                background:#2b251b;
                border:1px solid #9b7332;
                border-left:4px solid #f5b942;
                border-radius:10px;
                padding:15px 18px;
                color:#f5dfb4;
                line-height:1.6;
                margin-bottom:12px;
            ">
                <strong style="color:#ffd27a;">PERMANENT DELETION</strong>
                <p style="margin:6px 0 0 0;color:#f5dfb4;">
                    Permanent deletion removes this dataset from MATRIQ's
                    managed storage. It cannot be recovered through MATRIQ
                    afterward. It does not delete the original file on
                    your computer.
                </p>
            </div>
            """)

            _render_remove_uploaded_dataset(selected_key)


# =========================================================
# MAIN DATASET MANAGER
# =========================================================

def render_dataset_manager():
    initialize_datasets()

    st.markdown("---")
    st.markdown("### Dataset Manager")

    st.caption(
        "Choose the built-in UCI Mathematics dataset or upload your own. "
        "Uploaded datasets are saved in MATRIQ and remain available "
        "after restarting Streamlit."
    )

    choice = st.radio(
        "How would you like to provide your dataset?",
        [
            "Use an available dataset",
            "Upload a new dataset",
        ],
        horizontal=True,
        key="matriq_dataset_source_choice",
    )

    if choice == "Use an available dataset":
        options = available_datasets()
        keys = list(options.keys())

        current = st.session_state.get(ACTIVE_KEY, UCI_KEY)

        if current not in keys:
            current = UCI_KEY

        manager_key = "matriq_manager_dataset_choice"

        if st.session_state.get(manager_key) not in keys:
            st.session_state[manager_key] = current

        selected = st.selectbox(
            "Select dataset for MATRIQ",
            options=keys,
            format_func=lambda key: options[key],
            key=manager_key,
        )

        st.session_state[ACTIVE_KEY] = selected

        dataframe, label = get_active_dataset()

        st.caption(
            f"Selected: {label} · {len(dataframe):,} rows × "
            f"{len(dataframe.columns):,} columns"
        )

        if selected == UCI_KEY:
            st.html(
                """
                <div class="dm-callout dm-callout-info">
                    <span class="dm-callout-mark"></span>
                    <div>
                        <strong>BUILT-IN DATASET</strong>
                        <p>The original UCI Student Performance Mathematics
                        dataset remains available and unchanged.</p>
                    </div>
                </div>
                """
            )
        else:
            st.html(
                """
                <div class="dm-callout dm-callout-success">
                    <span class="dm-callout-mark"></span>
                    <div>
                        <strong>UPLOADED DATASET SELECTED</strong>
                        <p>This dataset is saved in MATRIQ's managed storage.</p>
                    </div>
                </div>
                """
            )

    else:
        _render_upload_controls()

    _render_manage_existing_uploads()

    st.html(
        """
        <div class="dm-callout dm-callout-warning">
            <span class="dm-callout-mark"></span>
            <div>
                <strong>DATA PRIVACY</strong>
                <p>Uploaded datasets are stored in
                data/matriq_uploads. Avoid uploading identifiable student
                information unless you have appropriate authorization.</p>
            </div>
        </div>
        """
    )
