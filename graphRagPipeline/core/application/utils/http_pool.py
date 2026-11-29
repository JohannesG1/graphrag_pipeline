from __future__ import annotations

import requests
from requests.adapters import HTTPAdapter

# Chat- und Embeddingclient sind prozessweite Singletons, deren Session sich
# alle Indexierungsthreads teilen. Der urllib3-Default von zehn Verbindungen
# liegt unter dem Threadpool, aus dem FastAPI synchrone Endpunkte bedient -
# jeder Aufruf darueber hinaus baut eine Wegwerfverbindung samt TLS-Handshake
# auf und deckelt den Indexierungsdurchsatz still auf zehn parallele Anfragen.
CONNECTION_POOL_SIZE = 64


def with_connection_pool(
    session: requests.Session, pool_size: int = CONNECTION_POOL_SIZE
) -> requests.Session:
    """Mount an adapter whose pool covers every concurrent request thread."""
    if pool_size < 1:
        raise ValueError("pool_size must be positive")
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session
