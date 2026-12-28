//! Native file dialogs.
//!
//! Under `--ui-script` automation no native dialog ever opens (it would appear on the user's
//! desktop and block the script): each dialog instead takes the next answer the script queued
//! with an `answer` step, or is cancelled when there is none.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Scripted answers; `Some` while automation runs.
static SCRIPTED: Mutex<Option<VecDeque<Option<Vec<PathBuf>>>>> = Mutex::new(None);

/// Switches dialogs to scripted answers for the rest of the process.
pub fn use_scripted_answers() {
    if let Ok(mut s) = SCRIPTED.lock() {
        s.get_or_insert_with(VecDeque::new);
    }
}

/// Queues the answer for the next dialog (`None`: the dialog is cancelled).
pub fn queue_answer(paths: Option<Vec<PathBuf>>) {
    if let Ok(mut s) = SCRIPTED.lock() {
        s.get_or_insert_with(VecDeque::new).push_back(paths);
    }
}

/// Whether dialogs get scripted answers.
pub fn is_scripted() -> bool {
    SCRIPTED.lock().is_ok_and(|s| s.is_some())
}

/// `Some(answer)` when dialogs are scripted.
fn scripted(title: &str) -> Option<Option<Vec<PathBuf>>> {
    let mut s = SCRIPTED.lock().ok()?;
    let queue = s.as_mut()?;
    let answer = queue.pop_front().flatten();
    log::info!("ui-script: dialog {title:?} answered {answer:?}");
    Some(answer)
}

/// A file dialog with the parts of `rfd::FileDialog` the app uses.
pub struct FileDialog {
    inner: rfd::FileDialog,
    title: String,
}

impl std::fmt::Debug for FileDialog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FileDialog")
            .field("title", &self.title)
            .finish_non_exhaustive()
    }
}

impl FileDialog {
    #[allow(clippy::new_without_default)]
    pub fn new() -> FileDialog {
        FileDialog {
            inner: rfd::FileDialog::new(),
            title: String::new(),
        }
    }

    pub fn set_title(mut self, title: &str) -> Self {
        self.title = title.to_owned();
        self.inner = self.inner.set_title(title);
        self
    }

    pub fn add_filter(mut self, name: &str, extensions: &[&str]) -> Self {
        self.inner = self.inner.add_filter(name, extensions);
        self
    }

    pub fn set_file_name(mut self, name: impl Into<String>) -> Self {
        self.inner = self.inner.set_file_name(name);
        self
    }

    pub fn set_directory(mut self, dir: impl AsRef<Path>) -> Self {
        self.inner = self.inner.set_directory(dir);
        self
    }

    pub fn pick_file(self) -> Option<PathBuf> {
        match scripted(&self.title) {
            Some(answer) => answer.and_then(|v| v.into_iter().next()),
            None => self.inner.pick_file(),
        }
    }

    pub fn pick_files(self) -> Option<Vec<PathBuf>> {
        match scripted(&self.title) {
            Some(answer) => answer,
            None => self.inner.pick_files(),
        }
    }

    pub fn pick_folder(self) -> Option<PathBuf> {
        match scripted(&self.title) {
            Some(answer) => answer.and_then(|v| v.into_iter().next()),
            None => self.inner.pick_folder(),
        }
    }

    pub fn save_file(self) -> Option<PathBuf> {
        match scripted(&self.title) {
            Some(answer) => answer.and_then(|v| v.into_iter().next()),
            None => self.inner.save_file(),
        }
    }
}
