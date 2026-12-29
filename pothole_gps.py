import math

METERS_PER_DEGREE = 111320


def gps_bearing(previous, current):
    lat1, lon1 = previous
    lat2, lon2 = current
    if previous == current:
        return None
    lat1, lat2 = math.radians(lat1), math.radians(lat2)
    delta_lon = math.radians(lon2 - lon1)
    east = math.sin(delta_lon) * math.cos(lat2)
    north = (math.cos(lat1) * math.sin(lat2)
             - math.sin(lat1) * math.cos(lat2) * math.cos(delta_lon))
    return math.degrees(math.atan2(east, north)) % 360


def estimate_pothole_coordinates(latitude, longitude, distance_m, heading):
    if distance_m is None or heading is None:
        return None, None
    longitude_scale = METERS_PER_DEGREE * math.cos(math.radians(latitude))
    if abs(longitude_scale) < 1e-6:
        return None, None
    theta = math.radians(heading)
    pothole_latitude = latitude + distance_m * math.cos(theta) / METERS_PER_DEGREE
    if not -90 <= pothole_latitude <= 90:
        return None, None
    pothole_longitude = longitude + distance_m * math.sin(theta) / longitude_scale
    return pothole_latitude, (pothole_longitude + 180) % 360 - 180


def destination(latitude, longitude, distance, heading):
    """Advance on a spherical Earth, including across the antimeridian."""
    lat, lon, bearing = map(math.radians, (latitude, longitude, heading))
    arc = distance / 6371008.8
    next_lat = math.asin(max(-1, min(1, math.sin(lat) * math.cos(arc)
                                   + math.cos(lat) * math.sin(arc) * math.cos(bearing))))
    next_lon = lon + math.atan2(math.sin(bearing) * math.sin(arc) * math.cos(lat),
                               math.cos(arc) - math.sin(lat) * math.sin(next_lat))
    return math.degrees(next_lat), (math.degrees(next_lon) + 180) % 360 - 180


def camera_displacement(depth, bbox, width, height, heading, horizontal_fov, pitch):
    """Approximate ground displacement from calibrated optical-axis depth."""
    focal = width / (2 * math.tan(math.radians(horizontal_fov) / 2))
    x1, y1, x2, y2 = bbox
    right = depth * ((x1 + x2 - width) / 2) / focal
    down = depth * ((y1 + y2 - height) / 2) / focal
    tilt = math.radians(pitch)
    forward = depth * math.cos(tilt) - down * math.sin(tilt)
    bearing = math.radians(heading) + math.atan2(right, forward)
    ground_distance = math.hypot(right, forward)
    camera_range = math.hypot(depth, right, down)
    return camera_range, ground_distance * math.sin(bearing), ground_distance * math.cos(bearing)
