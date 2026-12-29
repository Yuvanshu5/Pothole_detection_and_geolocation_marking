function createPotholeMarker() {
    const element = document.createElement('div');
    element.className = 'pothole-point';
    element.setAttribute('aria-label', 'Pothole details');
    return new maplibregl.Marker({ element, anchor: 'center' });
}
