import numpy as np
import pytest

from pogbench.geometry.angles import (
    angular_error_deg,
    pitchyaw_to_vector,
    rotation_to_euler_deg,
    vector_to_pitchyaw,
)
from pogbench.geometry.camera import (
    distance_from_iris,
    focal_from_iris,
    intrinsics_from_fov,
    scale_intrinsics,
)
from pogbench.geometry.normalization import (
    FACE,
    normalize_image,
    normalize_vector,
    normalizing_rotation,
)
from pogbench.geometry.screen import (
    camera_to_screen_mm,
    intersect_screen,
    screen_mm_to_camera,
    visual_angle_deg,
)


def test_looking_at_camera_is_zero_pitch_yaw():
    assert np.allclose(vector_to_pitchyaw(np.array([0.0, 0.0, -1.0])), [0, 0])
    assert np.allclose(pitchyaw_to_vector(np.array([0.0, 0.0])), [0, 0, -1])


def test_pitchyaw_roundtrip():
    rng = np.random.default_rng(0)
    py = rng.uniform(-0.6, 0.6, size=(500, 2))
    assert np.allclose(vector_to_pitchyaw(pitchyaw_to_vector(py)), py)


def test_sign_conventions():
    # looking up (camera y is down) → pitch > 0; toward camera -x (participant's right) → yaw > 0
    assert vector_to_pitchyaw(np.array([0.0, -0.3, -1.0]))[0] > 0
    assert vector_to_pitchyaw(np.array([-0.3, 0.0, -1.0]))[1] > 0


def test_angular_error_from_vectors():
    a = pitchyaw_to_vector(np.array([0.0, 0.0]))
    b = pitchyaw_to_vector(np.array([0.0, np.radians(10)]))
    assert angular_error_deg(a, b) == pytest.approx(10.0)
    assert angular_error_deg(a, a) == pytest.approx(0.0, abs=1e-6)


def test_screen_to_camera_axes():
    offset = (150.0, -6.0)  # centred camera 6 mm above a 300 mm wide screen
    centre_below = screen_mm_to_camera(np.array([150.0, 100.0]), offset)
    assert np.allclose(centre_below, [0, 106, 0])
    right = screen_mm_to_camera(np.array([250.0, 0.0]), offset)
    assert right[0] < 0  # participant's right = camera −x
    xy = np.array([[10.0, 20.0], [290.0, 180.0]])
    assert np.allclose(camera_to_screen_mm(screen_mm_to_camera(xy, offset), offset), xy)


def test_gaze_ray_round_trip_hits_the_target_pixel():
    offset = (150.0, -6.0)
    eye = np.array([10.0, 40.0, 550.0])
    target_mm = np.array([210.0, 95.0])
    target_cam = screen_mm_to_camera(target_mm, offset)
    gaze = pitchyaw_to_vector(vector_to_pitchyaw(target_cam - eye))
    hit = intersect_screen(eye, gaze)
    assert np.allclose(camera_to_screen_mm(hit, offset), target_mm, atol=1e-6)


def test_visual_angle():
    assert visual_angle_deg(10.47, 600) == pytest.approx(1.0, abs=0.01)


def test_iris_distance_inverse():
    f = focal_from_iris(iris_px=24.0, distance_mm=500.0)
    assert distance_from_iris(24.0, f) == pytest.approx(500.0)


def test_intrinsics_scale():
    k = intrinsics_from_fov(1920, 1080, 70)
    k2 = scale_intrinsics(k, 1280, 720)
    assert k2.fx == pytest.approx(k.fx * 2 / 3) and k2.cx == pytest.approx(640)


def test_euler_identity_and_signs():
    assert np.allclose(rotation_to_euler_deg(np.eye(3)), (0, 0, 0))
    a = np.radians(20)
    Ry = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    yaw, pitch, roll = rotation_to_euler_deg(Ry)
    assert yaw == pytest.approx(20, abs=1e-6) and abs(pitch) < 1e-6


def test_normalization_is_identity_for_centred_frontal_face():
    R = normalizing_rotation(np.array([0.0, 0.0, 600.0]), np.eye(3))
    assert np.allclose(R, np.eye(3))
    g = np.array([0.1, -0.2, -0.97])
    assert np.allclose(normalize_vector(g, R), g)


def test_normalization_rotation_is_orthonormal_and_points_at_face():
    centre = np.array([80.0, -40.0, 520.0])
    R = normalizing_rotation(centre, np.eye(3))
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.allclose(R @ (centre / np.linalg.norm(centre)), [0, 0, 1])


def test_normalize_image_shape():
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    img = np.zeros((720, 1280, 3), np.uint8)
    crop, R = normalize_image(img, np.array([20.0, 10.0, 600.0]), np.eye(3), K, FACE)
    assert crop.shape == (224, 224, 3) and R.shape == (3, 3)
