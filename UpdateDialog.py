from functools import partial

from PyQt6.QtCore import QUrl
from PyQt6.QtNetwork import (
    QNetworkAccessManager,
    QNetworkReply,
    QNetworkRequest,
)
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QTextBrowser,
    QVBoxLayout,
)


class UpdateDialog(QDialog):
    def __init__(self, parent=None, url: QUrl = QUrl('')):
        super().__init__(parent)

        self.url = url

        self.setWindowTitle("Update available")
        self.resize(600, 500)

        self.browser = QTextBrowser(self)

        layout = QVBoxLayout(self)
        layout.addWidget(self.browser)

        # Must be stored as an instance attribute.
        self.network_manager = QNetworkAccessManager(self)

        self.load_release_notes()

    def load_release_notes(self):
        request = QNetworkRequest(self.url)
        request.setRawHeader(b"Accept", b"text/html")
        request.setRawHeader(b"User-Agent", b"MassSpecProcessing")

        self.browser.setPlainText("Loading release notes...")

        reply = self.network_manager.get(request)
        reply.finished.connect(
            partial(self.handle_release_notes, reply, self.url)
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

            if reply.error() != QNetworkReply.NetworkError.NoError:
                self.browser.setPlainText(
                    f"Could not download release notes.\n\n"
                    f"HTTP status: {status}\n"
                    f"Error: {reply.errorString()}"
                )
                return

            raw_html = bytes(reply.readAll())

            if not raw_html:
                self.browser.setPlainText(
                    "The server returned an empty response."
                )
                return

            html = raw_html.decode("utf-8", errors="replace")

            # Allows relative links and images in the HTML to resolve.
            self.browser.document().setBaseUrl(url)
            self.browser.setHtml(html)

        finally:
            reply.deleteLater()