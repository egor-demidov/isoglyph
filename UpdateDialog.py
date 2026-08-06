from functools import partial

from PyQt6.QtCore import QUrl, QSettings
from PyQt6.QtNetwork import (
    QNetworkAccessManager,
    QNetworkReply,
    QNetworkRequest,
)
from PyQt6.QtWidgets import (
    QDialog,
    QLabel,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QHBoxLayout,
    QWidget
)
from PyQt6.QtGui import QDesktopServices


class UpdateDialog(QDialog):
    def __init__(
        self,
        skip_update_callback,
        parent=None,
        url: QUrl = QUrl(),
        download_link: QUrl = QUrl(),
    ):
        super().__init__(parent)

        self.skip_update_callback = skip_update_callback
        self.url = url
        self.download_link = download_link

        self.setWindowTitle("Update available")
        self.resize(400, 500)

        self.browser_label = QLabel(self)
        self.browser_label.setText('A new update is available. Here is what has changed:')

        self.browser = QTextBrowser(self)
        self.browser.setOpenExternalLinks(True)

        self.button_widget = QWidget(self)

        self.update_button = QPushButton(self.button_widget)
        self.update_button.setText('Download update')

        self.not_now_button = QPushButton(self.button_widget)
        self.not_now_button.setText('Not now')

        self.skip_update = QPushButton(self.button_widget)
        self.skip_update.setText('Skip this update')

        layout = QVBoxLayout(self)
        layout.addWidget(self.browser_label)
        layout.addWidget(self.browser)
        layout.addWidget(self.button_widget)

        button_layout = QHBoxLayout(self.button_widget)
        button_layout.addWidget(self.update_button)
        button_layout.addWidget(self.not_now_button)
        button_layout.addWidget(self.skip_update)

        # Assign button actions
        self.update_button.clicked.connect(self.handle_update)
        self.not_now_button.clicked.connect(self.close)
        self.skip_update.clicked.connect(lambda : self.skip_update_callback(self))

        # Must be retained for as long as network requests are active.
        self.network_manager = QNetworkAccessManager(self)

        self.load_release_notes()

    def handle_update(self):
        QDesktopServices.openUrl(
            QUrl(
                self.download_link
            )
        )

    def load_release_notes(self):
        if not self.url.isValid() or self.url.isEmpty():
            self.browser.setPlainText(
                "No release-notes URL was provided."
            )
            return

        request = QNetworkRequest(self.url)
        request.setRawHeader(
            b"Accept",
            b"text/markdown, text/plain;q=0.9, */*;q=0.1",
        )
        request.setRawHeader(
            b"User-Agent",
            b"MassSpecProcessing",
        )

        self.browser.setPlainText("Loading release notes...")

        reply = self.network_manager.get(request)
        reply.finished.connect(
            partial(
                self.handle_release_notes,
                reply,
                self.url,
            )
        )

    def handle_release_notes(
        self,
        reply: QNetworkReply,
        url: QUrl,
    ):
        try:
            status = reply.attribute(
                QNetworkRequest.Attribute.HttpStatusCodeAttribute
            )

            if (
                reply.error()
                != QNetworkReply.NetworkError.NoError
            ):
                self.browser.setPlainText(
                    "Could not download release notes.\n\n"
                    f"HTTP status: {status}\n"
                    f"Error: {reply.errorString()}"
                )
                return

            raw_markdown = bytes(reply.readAll())

            if not raw_markdown:
                self.browser.setPlainText(
                    "The server returned an empty response."
                )
                return

            markdown = raw_markdown.decode(
                "utf-8",
                errors="replace",
            )

            # Resolve relative links and images relative to the
            # Markdown document's URL.
            self.browser.document().setBaseUrl(url)

            self.browser.setMarkdown(markdown)

        finally:
            reply.deleteLater()