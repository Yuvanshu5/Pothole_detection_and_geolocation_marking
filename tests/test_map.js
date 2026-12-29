const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const { test } = require('node:test');

test('video map uses estimated GPS and updates the existing track marker', async () => {
    const elements = new Map();
    const buttons = ['start', 'stop', 'reset'].map(action => ({
        dataset: { videoAction: action }, addEventListener() {},
    }));
    const form = {
        addEventListener() {}, querySelectorAll: () => buttons, querySelector: () => ({}),
    };
    elements.set('video-form', form);
    const markers = [];
    class Marker {
        constructor(options) { this.options = options; markers.push(this); }
        setLngLat(point) { this.point = Array.from(point); return this; }
        setPopup(popup) { this.popup = popup; return this; }
        getPopup() { return this.popup; }
        addTo() { return this; }
        remove() { this.removed = true; }
    }
    class Popup {
        setText(text) { this.text = text; return this; }
    }
    let nextPoll;
    const first = { pothole_id: 'P1', latitude: 15, longitude: 77, pothole_latitude: 15.0001,
        pothole_longitude: 77.0002, distance_m: 8, confidence: 0.87 };
    let state = {
        status: 'running', job_id: 'one', seconds: 1, processed: 1, vehicle: [15, 77, 0], potholes: [first],
    };
    const scripts = ['static/marker.js', 'static/video.js'].map(path => fs.readFileSync(path, 'utf8'));
    vm.runInNewContext(scripts.join('\n'), {
        document: {
            createElement: () => ({ setAttribute() {} }),
            getElementById(id) {
                if (!elements.has(id)) elements.set(id, { removeAttribute() {}, replaceChildren() {} });
                return elements.get(id);
            },
        },
        maplibregl: { Marker, Popup },
        map: { jumpTo() {}, getBounds: () => ({ contains: () => true }) },
        fetch: async () => ({ ok: true, json: async () => state }),
        setTimeout: callback => { nextPoll = callback; },
    });
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(markers.length, 2);
    assert.equal(markers[0].options.color, 'green');
    assert.equal(markers[1].options.element.className, 'pothole-point');
    assert.equal(markers[1].options.anchor, 'center');
    assert.deepEqual(markers[0].point, [77, 15]);
    assert.deepEqual(markers[1].point, [77.0002, 15.0001]);
    assert.match(markers[1].popup.text, /Estimated pothole.*87.0%.*8.0 m/);

    state = { ...state, seconds: 2, vehicle: [15.00005, 77, 0],
        potholes: [{ ...first, pothole_latitude: 15.00011, distance_m: 5 }] };
    await nextPoll();
    assert.equal(markers.length, 2);
    assert.deepEqual(markers[0].point, [77, 15.00005]);
    assert.deepEqual(markers[1].point, [77.0002, 15.00011]);
    assert.match(markers[1].popup.text, /5.0 m/);

    state = { status: 'idle' };
    await nextPoll();
    assert.ok(markers.every(marker => marker.removed));
});
