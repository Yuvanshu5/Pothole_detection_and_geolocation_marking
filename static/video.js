(() => {
    const byId = id => document.getElementById(id);
    const form = byId('video-form');
    const actions = Object.fromEntries(
        [...form.querySelectorAll('[data-video-action]')].map(button => [button.dataset.videoAction, button])
    );
    const markers = new Map();
    let vehicleMarker;
    let activeJob;
    let renderedFrame;
    let busy = false;
    let status = 'idle';
    let revision = 0;

    function controls() {
        const active = ['running', 'stopping'].includes(status);
        form.querySelector('[type="submit"]').disabled = busy || active;
        actions.start.disabled = busy || status !== 'ready';
        actions.stop.disabled = busy || status !== 'running';
        actions.reset.disabled = busy || active || status === 'idle';
    }

    function render(state) {
        status = state.status;
        const preview = byId('video-preview');
        if (state.job_id !== activeJob) {
            vehicleMarker?.remove();
            vehicleMarker = undefined;
            markers.forEach(marker => marker.remove());
            markers.clear();
            activeJob = state.job_id;
            renderedFrame = undefined;
            preview.removeAttribute('src');
        }
        byId('video-status').textContent = state.error || (status === 'idle' ? 'No video uploaded' : status);
        byId('video-metadata').textContent = state.name
            ? `${state.name} · ${state.duration.toFixed(1)} s · ${state.fps.toFixed(2)} FPS · ${state.width} × ${state.height}`
            : '';
        const progress = byId('video-progress');
        progress.max = Math.max(1, state.frames || 0, state.processed || 0);
        progress.value = state.processed || 0;
        byId('vehicle-position').textContent = '';
        if (state.vehicle) {
            const [latitude, longitude, heading] = state.vehicle;
            const point = [longitude, latitude];
            byId('vehicle-position').textContent =
                `Simulated vehicle at ${state.seconds.toFixed(2)} s · ${latitude.toFixed(6)}, ${longitude.toFixed(6)} · ${heading.toFixed(1)}°`;
            if (typeof maplibregl !== 'undefined') {
                if (!vehicleMarker) {
                    vehicleMarker = new maplibregl.Marker({ color: 'green' }).setLngLat(point)
                        .setPopup(new maplibregl.Popup().setText('Simulated vehicle')).addTo(map);
                    map.jumpTo({ center: point, zoom: 17 });
                }
                vehicleMarker.setLngLat(point);
                if (!map.getBounds().contains(point)) map.jumpTo({ center: point });
            }
        }
        if (typeof maplibregl !== 'undefined') {
            for (const record of state.potholes || []) {
                const marker = markers.get(record.pothole_id) || createPotholeMarker();
                marker.setLngLat([record.pothole_longitude, record.pothole_latitude]);
                const label = `Estimated pothole · ${(record.confidence * 100).toFixed(1)}% · ${record.distance_m.toFixed(1)} m`;
                if (markers.has(record.pothole_id)) marker.getPopup().setText(label);
                else {
                    marker.setPopup(new maplibregl.Popup().setText(label)).addTo(map);
                    markers.set(record.pothole_id, marker);
                }
            }
        }
        preview.hidden = !state.preview;
        if (state.preview && state.processed !== renderedFrame) {
            preview.src = 'data:image/jpeg;base64,' + state.preview;
            renderedFrame = state.processed;
        }
        const detections = state.detections || [];
        byId('video-detection-heading').hidden = !detections.length;
        byId('video-detections').replaceChildren(...detections.map(detectionRow));
        const earlierSample = state.depth_sample && state.depth_sample.seconds !== state.seconds
            ? state.depth_sample : null;
        const heading = byId('video-sample-heading');
        heading.hidden = !earlierSample;
        heading.textContent = earlierSample
            ? `Latest depth sample at ${earlierSample.seconds.toFixed(2)} s` : '';
        byId('video-sample-detections').replaceChildren(...(earlierSample?.detections || []).map(detectionRow));
        controls();
    }

    function detectionRow(detection) {
        const item = document.createElement('li');
        const confidence = (detection.confidence * 100).toFixed(1) + '%';
        const distance = detection.distance_m == null ? '' : ` · ${detection.distance_m.toFixed(2)} m`;
        const projection = detection.delta_x == null ? '' :
            ` · ΔX ${detection.delta_x.toFixed(2)} m east · ΔY ${detection.delta_y.toFixed(2)} m north` +
            ` · Estimated GPS ${detection.pothole_latitude.toFixed(6)}, ${detection.pothole_longitude.toFixed(6)}`;
        item.textContent = `${confidence}${distance} · ${detection.range_status}${projection}`;
        return item;
    }

    async function command(action, body) {
        busy = true;
        revision++;
        controls();
        const error = byId('video-error');
        error.textContent = '';
        try {
            const response = await fetch('/video/' + action, { method: 'POST', body });
            if (response.status === 413) throw new Error('Video exceeds the upload limit.');
            const data = await response.json();
            if (!response.ok) throw new Error(data.error || 'Request failed.');
            render(data);
            if (action === 'reset') form.reset();
        } catch (problem) {
            error.textContent = problem.message;
        } finally {
            busy = false;
            controls();
        }
    }

    form.addEventListener('submit', event => {
        event.preventDefault();
        command('upload', new FormData(form));
    });
    for (const [action, button] of Object.entries(actions)) {
        button.addEventListener('click', () => {
            if (action !== 'start') {
                command(action);
                return;
            }
            const settings = [...form.elements].filter(field => field.name && field.name !== 'video');
            if (!settings.every(field => field.reportValidity())) return;
            command(action, new URLSearchParams(settings.map(field => [field.name, field.value])));
        });
    }

    async function poll() {
        const before = revision;
        try {
            if (!busy) {
                const response = await fetch('/video/status');
                if (response.ok) {
                    const state = await response.json();
                    if (!busy && before === revision) render(state);
                }
            }
        } catch {
            byId('video-status').textContent = 'Unable to reach Flask';
        } finally {
            setTimeout(poll, ['running', 'stopping'].includes(status) ? 250 : 1000);
        }
    }

    controls();
    poll();
})();
