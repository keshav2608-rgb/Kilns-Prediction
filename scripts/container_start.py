"""Initialize configured PostGIS, then serve the application."""
import os
from kiln_monitor.database import initialize

if __name__ == '__main__':
    url = os.environ.get('DATABASE_URL')
    if url:
        initialize(url)
        from kiln_monitor.app import load_active_map_payload
        from kiln_monitor.database import screen_and_store, latest_result
        if latest_result(url) is None:
            payload = load_active_map_payload()
            screen_and_store(url, payload['screened'], payload['receptors'])
    os.execvp('uvicorn', ['uvicorn', 'kiln_monitor.app:create_app', '--factory', '--host', '0.0.0.0', '--port', '8000'])
