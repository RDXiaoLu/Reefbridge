# Copyright (c) OpenMMLab. All rights reserved.
from typing import Sequence, Tuple

import cv2
import numpy as np
from mmcv.transforms import BaseTransform
from mmcv.transforms.utils import cache_randomness

from mmdet.registry import TRANSFORMS


Range = Tuple[float, float]


def _check_range(name: str, value: Sequence[float],
                 lower_bound: float = None) -> Range:
    if len(value) != 2:
        raise ValueError(f'{name} must contain exactly two values.')
    low, high = float(value[0]), float(value[1])
    if low > high:
        raise ValueError(f'{name} must be ordered, but got {value}.')
    if lower_bound is not None and low < lower_bound:
        raise ValueError(
            f'{name} must be at least {lower_bound}, but got {value}.')
    return low, high


@TRANSFORMS.register_module()
class RandomUnderwaterDegradation(BaseTransform):
    """Apply a geometry-preserving random underwater image formation model.

    The transform operates in linear-light BGR space:

    .. math::

        I_c(x) = J_c(x)t_c(x) + A_c(1-t_c(x)),
        \quad t_c(x) = \exp(-\beta_c d(x)).

    Channel-dependent attenuation and ambient backscatter simulate a range of
    water conditions. Mild blur and sensor noise model scattering and capture
    degradation. Bounding boxes, masks and all geometric metadata are left
    unchanged.

    This transform is intended as a controlled augmentation baseline. It does
    not estimate target-domain statistics.

    Args:
        prob: Probability of applying the transform.
        severity_range: Range of the sampled optical path length.
        beta_bgr_ranges: Attenuation coefficient ranges in BGR order.
        ambient_bgr_ranges: Ambient water-light ranges in BGR order, scaled
            to [0, 1].
        exposure_range: Multiplicative exposure range after image formation.
        spatial_slope_range: Range for horizontal and vertical depth slopes.
        radial_depth_range: Range for radial depth variation.
        blur_prob: Probability of applying Gaussian blur after degradation.
        blur_sigma_range: Gaussian blur sigma range.
        noise_std_range: Gaussian sensor-noise standard deviation range in
            normalized [0, 1] intensity units.
        gamma: Gamma used to convert between encoded and linear-light values.
    """

    def __init__(
            self,
            prob: float = 0.7,
            severity_range: Range = (0.15, 1.0),
            beta_bgr_ranges: Sequence[Range] = (
                (0.20, 0.55),
                (0.30, 0.75),
                (0.65, 1.35),
            ),
            ambient_bgr_ranges: Sequence[Range] = (
                (0.30, 0.70),
                (0.25, 0.60),
                (0.05, 0.30),
            ),
            exposure_range: Range = (0.75, 1.15),
            spatial_slope_range: Range = (-0.25, 0.25),
            radial_depth_range: Range = (0.0, 0.30),
            blur_prob: float = 0.5,
            blur_sigma_range: Range = (0.10, 1.10),
            noise_std_range: Range = (0.0, 0.012),
            gamma: float = 2.2) -> None:
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f'prob must be in [0, 1], but got {prob}.')
        if not 0.0 <= blur_prob <= 1.0:
            raise ValueError(
                f'blur_prob must be in [0, 1], but got {blur_prob}.')
        if len(beta_bgr_ranges) != 3:
            raise ValueError('beta_bgr_ranges must contain three BGR ranges.')
        if len(ambient_bgr_ranges) != 3:
            raise ValueError(
                'ambient_bgr_ranges must contain three BGR ranges.')
        if gamma <= 0:
            raise ValueError(f'gamma must be positive, but got {gamma}.')

        self.prob = float(prob)
        self.severity_range = _check_range(
            'severity_range', severity_range, 0.0)
        self.beta_bgr_ranges = tuple(
            _check_range(f'beta_bgr_ranges[{index}]', value, 0.0)
            for index, value in enumerate(beta_bgr_ranges))
        self.ambient_bgr_ranges = tuple(
            _check_range(f'ambient_bgr_ranges[{index}]', value, 0.0)
            for index, value in enumerate(ambient_bgr_ranges))
        if any(high > 1.0 for _, high in self.ambient_bgr_ranges):
            raise ValueError('ambient_bgr_ranges values must be in [0, 1].')
        self.exposure_range = _check_range(
            'exposure_range', exposure_range, 0.0)
        self.spatial_slope_range = _check_range(
            'spatial_slope_range', spatial_slope_range)
        self.radial_depth_range = _check_range(
            'radial_depth_range', radial_depth_range, 0.0)
        self.blur_prob = float(blur_prob)
        self.blur_sigma_range = _check_range(
            'blur_sigma_range', blur_sigma_range, 0.0)
        self.noise_std_range = _check_range(
            'noise_std_range', noise_std_range, 0.0)
        self.gamma = float(gamma)

    @cache_randomness
    def _should_apply(self) -> bool:
        return bool(np.random.random() < self.prob)

    @cache_randomness
    def _sample_parameters(self) -> dict:
        return dict(
            severity=float(np.random.uniform(*self.severity_range)),
            beta_bgr=np.asarray([
                np.random.uniform(*value)
                for value in self.beta_bgr_ranges
            ], dtype=np.float32),
            ambient_bgr=np.asarray([
                np.random.uniform(*value)
                for value in self.ambient_bgr_ranges
            ], dtype=np.float32),
            exposure=float(np.random.uniform(*self.exposure_range)),
            slope_x=float(np.random.uniform(*self.spatial_slope_range)),
            slope_y=float(np.random.uniform(*self.spatial_slope_range)),
            radial=float(np.random.uniform(*self.radial_depth_range)),
            apply_blur=bool(np.random.random() < self.blur_prob),
            blur_sigma=float(np.random.uniform(*self.blur_sigma_range)),
            noise_std=float(np.random.uniform(*self.noise_std_range)))

    @staticmethod
    def _depth_map(height: int, width: int, severity: float,
                   slope_x: float, slope_y: float,
                   radial: float) -> np.ndarray:
        yy, xx = np.meshgrid(
            np.linspace(-1.0, 1.0, height, dtype=np.float32),
            np.linspace(-1.0, 1.0, width, dtype=np.float32),
            indexing='ij')
        relative_depth = (
            1.0 + slope_x * xx + slope_y * yy
            + radial * (xx * xx + yy * yy))
        relative_depth = np.clip(relative_depth, 0.35, 1.75)
        return severity * relative_depth

    def transform(self, results: dict) -> dict:
        if not self._should_apply():
            return results
        if 'img' not in results:
            raise KeyError('RandomUnderwaterDegradation requires "img".')

        image = results['img']
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                'RandomUnderwaterDegradation expects an HWC BGR image.')

        original_dtype = image.dtype
        normalized = image.astype(np.float32)
        if np.issubdtype(original_dtype, np.integer) or normalized.max() > 1.5:
            normalized /= 255.0
        normalized = np.clip(normalized, 0.0, 1.0)

        params = self._sample_parameters()
        height, width = normalized.shape[:2]
        depth = self._depth_map(
            height, width, params['severity'], params['slope_x'],
            params['slope_y'], params['radial'])
        transmission = np.exp(
            -depth[..., None] * params['beta_bgr'][None, None, :])

        linear_image = np.power(normalized, self.gamma)
        linear_ambient = np.power(
            params['ambient_bgr'][None, None, :], self.gamma)
        degraded = (
            linear_image * transmission
            + linear_ambient * (1.0 - transmission))
        degraded = np.power(np.clip(degraded, 0.0, 1.0), 1.0 / self.gamma)
        degraded *= params['exposure']

        if params['apply_blur'] and params['blur_sigma'] > 0:
            degraded = cv2.GaussianBlur(
                degraded, (0, 0), sigmaX=params['blur_sigma'],
                sigmaY=params['blur_sigma'])
        if params['noise_std'] > 0:
            degraded += np.random.normal(
                0.0, params['noise_std'], degraded.shape).astype(np.float32)
        degraded = np.clip(degraded, 0.0, 1.0)

        if np.issubdtype(original_dtype, np.integer):
            degraded = np.rint(degraded * 255.0).astype(original_dtype)
        elif image.astype(np.float32).max() > 1.5:
            degraded = (degraded * 255.0).astype(original_dtype)
        else:
            degraded = degraded.astype(original_dtype)

        results['img'] = degraded
        results['underwater_degradation'] = dict(
            severity=params['severity'],
            beta_bgr=params['beta_bgr'].tolist(),
            ambient_bgr=params['ambient_bgr'].tolist(),
            exposure=params['exposure'],
            blur_sigma=(
                params['blur_sigma'] if params['apply_blur'] else 0.0),
            noise_std=params['noise_std'])
        return results

    def __repr__(self) -> str:
        return (
            f'{self.__class__.__name__}('
            f'prob={self.prob}, '
            f'severity_range={self.severity_range}, '
            f'beta_bgr_ranges={self.beta_bgr_ranges}, '
            f'ambient_bgr_ranges={self.ambient_bgr_ranges}, '
            f'exposure_range={self.exposure_range}, '
            f'blur_prob={self.blur_prob}, '
            f'blur_sigma_range={self.blur_sigma_range}, '
            f'noise_std_range={self.noise_std_range})')
