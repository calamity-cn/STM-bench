# utils/feature_extractor.py
import numpy as np
import os
from typing import Dict, List, Optional
from config import Config

class FeatureExtractor:
    """STM图像特征提取器"""

    FEATURE_SCHEMA_VERSION = 16

    # ------------------------------------------------------------------
    # 比例尺-模糊残差方程（blur scale residual）—— 小比例图分段放宽
    #
    # blur_score 是拉普拉斯型统计量（数值越小图像越"显糊"）。同一物理
    # 清晰度的 STM 图，比例尺越小（放大倍率越高）score 越低、天然越
    # "显糊"；若用统一标准去判模糊，会系统性冤枉小比例尺图片。
    #
    # 依 371 张已标注图片校准（2026-09-15）：取非"图像模糊"总体的
    # blur_score 按比例尺分组中位数，做加权 log 线性拟合（权重=各档
    # 样本数，R²≈0.20，趋势方向稳健），得到大比例段基准线：
    #     base(scale_nm) = SLOPE * log10(scale_nm) + INTERCEPT
    #
    # 2026-09-15 修订：仅靠这条基准线，5nm 及以下仍然判得太严（实测
    # 小比例图上"清晰区域下界"与残差都系统性偏低）。因此按用户规定把
    # 比例尺 < SMALL_SCALE_THRESHOLD_NM（10nm）的图统一视为【小比例图】，
    # 方程改为两段式：
    #
    #   scale >= 10nm： expected = base(scale)                     （维持原基准）
    #   scale <  10nm： expected = base(scale)
    #                             − SLOPE*(GAIN−1)*(log10(10) − log10(scale))
    #                   即小比例段把 log 斜率放大 GAIN 倍，expected 下降更快；
    #                   为免无限放宽，再夹在 [MIN_RATIO*base(10), base(10)] 内。
    #
    # 残差 blur_scale_residual = blur_score − expected：
    #   > 0 → 比同比例尺的正常水平更清晰
    #   < 0 → 比同比例尺的正常水平更模糊
    # 小比例段 expected 更低 ⇒ 同样的 blur_score 残差更大 ⇒ 不再被苛判
    # 为模糊，也就是"比例尺越小，模糊判定越宽松"。
    #
    # 放宽倍数（小比例放宽系数，供预测期策略与界面显示使用）：
    #   relief(scale) = base(10) / expected(scale) ∈ [1.0, 1/MIN_RATIO]
    # 10nm 处 relief=1.0（与基准线无缝相接），5nm ≈ 1.58，3.3nm 及以下
    # 饱和于 1/0.45 ≈ 2.22。
    # ------------------------------------------------------------------
    BLUR_SCALE_FIT_SLOPE = 0.018816
    BLUR_SCALE_FIT_INTERCEPT = 0.104570
    BLUR_SCALE_REFERENCE_NM = 50.0
    # 小比例图分界：比例尺 < 10nm 一律按"小比例图"放宽模糊判定
    SMALL_SCALE_THRESHOLD_NM = 10.0
    # 小比例段斜率放大倍数（模糊判定放宽强度）
    SMALL_SCALE_SLOPE_GAIN = 8.0
    # expected 相对 10nm 基准的最低比例（放宽上限 = 1/0.45 ≈ 2.22 倍）
    SMALL_SCALE_MIN_RATIO = 0.45
    # 显示比例尺档位（nm），与 Config.SCALE_BAR_RATIO 共同决定 displayed_scale_nm
    SCALE_BAR_LENGTHS_NM = [100, 50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1]

    @classmethod
    def base_blur_for_scale(cls, scale_nm: float) -> float:
        """大比例段基准线 base(scale_nm) = SLOPE*log10(scale) + INTERCEPT。"""
        import math
        return max(cls.BLUR_SCALE_FIT_SLOPE * math.log10(scale_nm)
                   + cls.BLUR_SCALE_FIT_INTERCEPT, 1e-4)

    # 小比例放宽倍数特征在特征向量中的位次（schema >= 16）。
    # 最终特征向量 = 基础特征 + Z控制器特征 + 图像特征，图像特征段内
    # blur_score=13 / blur_scale_expected=14 / blur_scale_residual=15 /
    # blur_scale_relief=16，与下方 names 列表一一对应。
    # 训练时 STMClassifierCNN.train() 会把真实特征名覆盖成 feature_i 占位名，
    # 预测期无法按名查找，故此处给出权威位次；新增/删除特征时必须同步更新。
    BLUR_SCALE_RELIEF_FEATURE_INDEX = 16

    @classmethod
    def expected_blur_for_scale(cls, displayed_scale_nm) -> float:
        """给定显示比例尺（nm），返回该比例尺下"正常清晰图"的预期 blur_score。

        两段式：
          >= 10nm 用小比例段基准线 base(scale)；
          <  10nm 在基准线上按 SMALL_SCALE_SLOPE_GAIN 放大斜率，使 expected
                 更快下降（= 判模糊更宽松），并夹在
                 [SMALL_SCALE_MIN_RATIO*base(10), base(10)] 之间。

        比例尺未知（None / inf / 非正数）时退回参考比例尺的预期值，
        即不施加任何放宽修正。
        """
        import math
        if (not displayed_scale_nm or not math.isfinite(displayed_scale_nm)
                or displayed_scale_nm <= 0):
            displayed_scale_nm = cls.BLUR_SCALE_REFERENCE_NM
        base = cls.base_blur_for_scale(displayed_scale_nm)
        threshold = cls.SMALL_SCALE_THRESHOLD_NM
        if displayed_scale_nm >= threshold:
            return base
        base_at_threshold = cls.base_blur_for_scale(threshold)
        slope_gain = max(cls.SMALL_SCALE_SLOPE_GAIN - 1.0, 0.0)
        relaxation = (cls.BLUR_SCALE_FIT_SLOPE * slope_gain
                      * (math.log10(threshold) - math.log10(displayed_scale_nm)))
        expected = base - relaxation
        floor = cls.SMALL_SCALE_MIN_RATIO * base_at_threshold
        return float(min(max(expected, floor), base_at_threshold))

    @classmethod
    def small_scale_blur_relief(cls, displayed_scale_nm) -> float:
        """小比例放宽系数 relief >= 1.0：模糊门槛被放宽的倍数。

        relief = base(10nm) / expected(scale)，10nm 处为 1.0（不放宽），
        比例尺越小越大，上限 1/SMALL_SCALE_MIN_RATIO。
        """
        import math
        if (not displayed_scale_nm or not math.isfinite(displayed_scale_nm)
                or displayed_scale_nm <= 0
                or displayed_scale_nm >= cls.SMALL_SCALE_THRESHOLD_NM):
            return 1.0
        base_at_threshold = cls.base_blur_for_scale(cls.SMALL_SCALE_THRESHOLD_NM)
        expected = cls.expected_blur_for_scale(displayed_scale_nm)
        return float(max(base_at_threshold / (expected + 1e-9), 1.0))

    @classmethod
    def displayed_scale_nm_for(cls, scan_range_m: float):
        """由扫描范围推算图片上标注的比例尺档位（nm）。"""
        target = scan_range_m * 1e9 * Config.SCALE_BAR_RATIO
        if target <= 0:
            return None
        return min(cls.SCALE_BAR_LENGTHS_NM,
                   key=lambda length: abs(length - target))
    
    def __init__(self):
        self.feature_names = []
    
    def extract_features(self, json_data: Dict, image_path: str = None) -> Optional[np.ndarray]:
        """从JSON数据中提取特征向量"""
        features = {}
        
        try:
            params = json_data.get('parameters', {})
            
            features = self._extract_basic_features(params)
            
            z_ctrl = params.get('Z_CONTROLLER', {})
            features.update(self._extract_z_controller_features(z_ctrl))
            
            features.update(self._extract_image_features(image_path, params))
            
            # 获取特征名称列表，排除 rec_temp（但我们保留它在特征中，只在显示时跳过）
            self.feature_names = list(features.keys())
            return np.array([features[name] for name in self.feature_names])
            
        except Exception as e:
            print(f"特征提取错误: {e}")
            return None

    def _extract_image_features(self, image_path: str = None, params: Dict = None) -> Dict:
        """提取与图像质量和缺陷形态相关的可解释特征。"""
        names = [
            'image_mean', 'image_std', 'image_range', 'image_entropy',
            'uniformity_score', 'vertical_periodicity', 'blur_score',
            'blur_scale_expected', 'blur_scale_residual', 'blur_scale_relief',
            'row_break_score', 'column_break_score', 'drift_score',
            'shape_complexity', 'clear_region_ratio',
            'clear_region_median', 'clear_region_min', 'blur_region_ratio',
            'dark_stripe_density', 'dark_stripe_frequency',
            'dark_stripe_repeatability', 'blue_background_fraction',
            'non_blue_line_density', 'non_blue_line_frequency',
            'non_blue_line_repeatability', 'row_color_jump_score',
            'row_color_discontinuity', 'row_color_continuity'
            , 'adjacent_segment_jump_score',
            'adjacent_segment_discontinuity', 'adjacent_segment_continuity',
            'black_stripe_row_ratio', 'jump_row_ratio',
            'row_median_jump_max', 'stripe_autocorr_peak',
            'tip_horizontal_directionality', 'tip_horizontal_streak_score',
            'tip_stretched_region_ratio', 'molecular_contour_clear_ratio',
            'molecular_contour_coverage', 'high_frequency_noise_score',
            'noise_texture_density', 'noise_horizontal_repeatability',
            'molecular_contour_scope_eligible'
        ]
        features = {name: 0.0 for name in names}
        features.update({f'shape_pixel_{index:03d}': 0.0 for index in range(256)})
        if not image_path or not os.path.isfile(image_path):
            return features

        try:
            from PIL import Image
            source_image = Image.open(image_path).convert('RGB')
            rgb = np.asarray(source_image, dtype=np.float32) / 255.0
            image = np.asarray(source_image.convert('L'), dtype=np.float32)
            if image.size == 0:
                return features

            scan_range_text = (params or {}).get('SCAN_RANGE', '')
            scan_range_m = float(str(scan_range_text).split()[0]) if scan_range_text else 0.0
            target_nm = scan_range_m * 1e9 * Config.SCALE_BAR_RATIO
            scale_lengths = [100, 50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1]
            displayed_scale_nm = min(
                scale_lengths,
                key=lambda length: abs(length - target_nm)
            ) if target_nm > 0 else float('inf')
            contour_scope_eligible = displayed_scale_nm <= 10.0
            features['molecular_contour_scope_eligible'] = float(contour_scope_eligible)

            blue_dominance = rgb[:, :, 2] - (rgb[:, :, 0] + rgb[:, :, 1]) / 2.0
            blue_pixels = blue_dominance > 0.08
            features['blue_background_fraction'] = float(np.mean(blue_pixels))

            # 正常扫描时，相邻行的颜色应平滑变化；突然变黑或变白会造成行间跳变。
            row_colors = np.median(rgb, axis=1)
            row_color_diffs = np.linalg.norm(np.diff(row_colors, axis=0), axis=1)
            if row_color_diffs.size:
                diff_median = float(np.median(row_color_diffs))
                diff_mad = float(np.median(np.abs(row_color_diffs - diff_median)))
                jump_threshold = max(diff_median + 6.0 * diff_mad, 0.025)
                abrupt_jumps = row_color_diffs > jump_threshold
                features['row_color_jump_score'] = float(np.percentile(row_color_diffs, 95))
                features['row_color_discontinuity'] = float(np.mean(abrupt_jumps))
                features['row_color_continuity'] = float(
                    1.0 - np.mean(np.clip(row_color_diffs / 0.25, 0.0, 1.0))
                )

            # 比较相邻两行同一横向线段的颜色，直接检测扫描连续性断裂。
            row_segment_diffs = np.linalg.norm(np.diff(rgb, axis=0), axis=2)
            if row_segment_diffs.size:
                segment_median = float(np.median(row_segment_diffs))
                segment_mad = float(
                    np.median(np.abs(row_segment_diffs - segment_median))
                )
                segment_threshold = max(segment_median + 6.0 * segment_mad, 0.04)
                abrupt_segments = row_segment_diffs > segment_threshold
                segment_jump_values = row_segment_diffs[abrupt_segments]
                if segment_jump_values.size:
                    features['adjacent_segment_jump_score'] = float(
                        np.percentile(segment_jump_values, 95)
                    )
                features['adjacent_segment_discontinuity'] = float(
                    np.mean(abrupt_segments)
                )
                features['adjacent_segment_continuity'] = float(
                    1.0 - np.mean(np.clip(row_segment_diffs / 0.35, 0.0, 1.0))
                )

            image -= image.min()
            image_range = float(image.max())
            normalized = image / (image_range + 1e-6)
            row_means = normalized.mean(axis=1)
            column_means = normalized.mean(axis=0)
            row_diff = np.abs(np.diff(row_means))
            column_diff = np.abs(np.diff(column_means))

            features['image_mean'] = float(normalized.mean())
            features['image_std'] = float(normalized.std())
            features['image_range'] = image_range / 255.0
            histogram, _ = np.histogram(normalized, bins=32, range=(0, 1), density=True)
            probabilities = histogram / (histogram.sum() + 1e-12)
            features['image_entropy'] = float(
                -np.sum(probabilities * np.log2(probabilities + 1e-12)) / 5.0
            )
            features['uniformity_score'] = float(1.0 / (1.0 + normalized.std()))

            # 周期性纵向条纹会让相邻列的平均值呈现明显频率峰。
            spectrum = np.abs(np.fft.rfft(column_means - column_means.mean()))
            if len(spectrum) > 3:
                periodic_peak = np.max(spectrum[2:])
                features['vertical_periodicity'] = float(
                    periodic_peak / (spectrum[1:].sum() + 1e-6)
                )

            # 拉普拉斯近似：二阶差分越小，图像越模糊。
            second_x = np.diff(normalized, n=2, axis=1)
            second_y = np.diff(normalized, n=2, axis=0)
            features['blur_score'] = float(
                np.mean(np.abs(second_x)) + np.mean(np.abs(second_y))
            )

            # 比例尺残差方程：把 blur_score 与"同比例尺正常水平"的差
            # 作为模糊判据，使小比例尺图片的模糊标准自动放宽。
            # 小比例图（<10nm）走第二段方程，expected 更低 ⇒ 残差更大 ⇒
            # 不再被苛判为模糊；放宽倍数同时作为独立特征给出。
            expected_blur = self.expected_blur_for_scale(displayed_scale_nm)
            features['blur_scale_expected'] = float(expected_blur)
            features['blur_scale_residual'] = float(
                features['blur_score'] - expected_blur
            )
            features['blur_scale_relief'] = float(
                self.small_scale_blur_relief(displayed_scale_nm)
            )

            # 针尖变钝/失真常表现为纹理沿水平方向拉伸成短线。
            gradient_x = np.abs(np.diff(normalized, axis=1))
            gradient_y = np.abs(np.diff(normalized, axis=0))
            horizontal_edges = float(np.mean(gradient_y))
            vertical_edges = float(np.mean(gradient_x))
            features['tip_horizontal_directionality'] = horizontal_edges / (
                vertical_edges + 1e-6
            )
            horizontal_profile = np.mean(gradient_y, axis=0)
            horizontal_spectrum = np.abs(
                np.fft.rfft(horizontal_profile - horizontal_profile.mean())
            )
            if len(horizontal_spectrum) > 2:
                features['tip_horizontal_streak_score'] = float(
                    np.max(horizontal_spectrum[1:]) /
                    (horizontal_spectrum[1:].sum() + 1e-6)
                )
            local_horizontal = np.abs(np.diff(normalized, axis=0))
            local_vertical = np.abs(np.diff(normalized, axis=1))
            stretched_regions = local_horizontal > (local_vertical.mean() * 1.8 + 1e-4)
            features['tip_stretched_region_ratio'] = float(
                np.mean(stretched_regions)
            )
            # 分子轮廓可辨识度：统计16个区域中是否同时存在稳定轮廓和局部对比度。
            local_contrast = np.abs(normalized - (
                np.roll(normalized, 1, axis=0) +
                np.roll(normalized, -1, axis=0) +
                np.roll(normalized, 1, axis=1) +
                np.roll(normalized, -1, axis=1)
            ) / 4.0)
            contour_energy = np.sqrt(
                gradient_x[:-1, :] ** 2 + gradient_y[:, :-1] ** 2
            )
            contour_scores = []
            for row_slice in np.array_split(np.arange(contour_energy.shape[0]), 4):
                for column_slice in np.array_split(np.arange(contour_energy.shape[1]), 4):
                    region_contour = contour_energy[np.ix_(row_slice, column_slice)]
                    region_contrast = local_contrast[np.ix_(row_slice, column_slice)]
                    contour_scores.append(float(
                        np.percentile(region_contour, 75) +
                        np.percentile(region_contrast, 75)
                    ))
            contour_scores = np.asarray(contour_scores, dtype=np.float32)
            contour_reference = float(np.percentile(contour_scores, 75))
            clear_contours = contour_scores >= max(contour_reference * 0.45, 0.008)
            if contour_scope_eligible:
                features['molecular_contour_clear_ratio'] = float(np.mean(clear_contours))
                features['molecular_contour_coverage'] = float(
                    np.mean(contour_scores) / (contour_reference + 1e-6)
                )
            # 高频残差：规则分子轮廓通常保留结构，而随机噪声在平滑后仍表现为高频残差。
            smooth = (
                normalized +
                np.roll(normalized, 1, axis=0) +
                np.roll(normalized, -1, axis=0) +
                np.roll(normalized, 1, axis=1) +
                np.roll(normalized, -1, axis=1)
            ) / 5.0
            high_frequency_residual = normalized - smooth
            residual_abs = np.abs(high_frequency_residual)
            features['high_frequency_noise_score'] = float(
                np.std(high_frequency_residual) / (np.std(normalized) + 1e-6)
            )
            noise_threshold = np.percentile(residual_abs, 85)
            noisy_pixels = residual_abs >= max(noise_threshold, 0.025)
            features['noise_texture_density'] = float(np.mean(noisy_pixels))
            horizontal_noise_profile = noisy_pixels.mean(axis=1)
            if len(horizontal_noise_profile) > 3:
                noise_spectrum = np.abs(
                    np.fft.rfft(horizontal_noise_profile - horizontal_noise_profile.mean())
                )
                features['noise_horizontal_repeatability'] = float(
                    np.max(noise_spectrum[1:]) /
                    (noise_spectrum[1:].sum() + 1e-6)
                )

            # 按区域判断清晰度：好图应有大多数区域保持稳定的局部细节。
            gradient_x = np.abs(np.diff(normalized, axis=1))
            gradient_y = np.abs(np.diff(normalized, axis=0))
            region_scores = []
            for row_slice in np.array_split(np.arange(normalized.shape[0]), 4):
                for column_slice in np.array_split(np.arange(normalized.shape[1]), 4):
                    region_x = gradient_x[np.ix_(row_slice, column_slice[:-1])]
                    region_y = gradient_y[np.ix_(row_slice[:-1], column_slice)]
                    region_scores.append(float(
                        (region_x.mean() if region_x.size else 0.0) +
                        (region_y.mean() if region_y.size else 0.0)
                    ))

            region_scores = np.asarray(region_scores, dtype=np.float32)
            region_reference = float(np.percentile(region_scores, 75))
            content_threshold = max(region_reference * 0.15, 0.001)
            content_regions = region_scores >= content_threshold
            # 清晰区域判据的绝对下限同样按比例尺放宽：小比例尺（<10nm）
            # 下高频梯度整体偏低，下限随残差方程同步缩小（小比例段
            # expected 更低 ⇒ scale_relief 更小 ⇒ 绝对下限更低），
            # 即"小比例图允许模糊"。
            scale_relief = expected_blur / self.expected_blur_for_scale(
                self.BLUR_SCALE_REFERENCE_NM
            )
            # 模糊判定门槛：0.45 -> 0.55，即"清晰区域"的认定更严格，
            # 同样的图会更容易被判为模糊（扩大模糊判定的覆盖范围，
            # 减少边界模糊图落入"不确定"）。小比例图再额外享受一次
            # 残差方程给出的放宽倍数：门槛除以 relief，判模糊更宽松。
            small_scale_relief = self.small_scale_blur_relief(displayed_scale_nm)
            clear_threshold = max(region_reference * 0.55, 0.002 * scale_relief)
            clear_threshold = clear_threshold / max(small_scale_relief, 1.0)
            clear_regions = region_scores >= clear_threshold
            if np.any(content_regions):
                clear_ratio = np.mean(clear_regions[content_regions])
                blur_ratio = 1.0 - clear_ratio
            else:
                clear_ratio = 0.0
                blur_ratio = 1.0
            features['clear_region_ratio'] = float(clear_ratio)
            features['clear_region_median'] = region_reference
            features['clear_region_min'] = float(np.min(region_scores))
            features['blur_region_ratio'] = float(blur_ratio)
            features['row_break_score'] = float(np.percentile(row_diff, 99))
            features['column_break_score'] = float(np.percentile(column_diff, 99))

            # 高频黑色条纹：统计暗像素集中成行/列的程度及重复次数。
            def stripe_profile_score(profile):
                profile = np.asarray(profile, dtype=np.float32)
                threshold = np.percentile(profile, 10)
                dark_positions = profile <= threshold
                changes = np.diff(np.concatenate(([False], dark_positions, [False])).astype(np.int8))
                starts = np.flatnonzero(changes == 1)
                ends = np.flatnonzero(changes == -1)
                runs = [(start, end) for start, end in zip(starts, ends) if end - start <= 8]
                if len(runs) < 3:
                    return 0.0, 0.0, 0.0
                positions = np.asarray([start for start, _ in runs])
                gaps = np.diff(positions)
                repeated_gaps = gaps[(gaps >= 2) & (gaps <= 16)]
                density = len(runs) / max(1, len(profile))
                frequency = len(repeated_gaps) / max(1, len(gaps))
                repeatability = len(repeated_gaps) / max(1, len(runs))
                return density, frequency, repeatability

            row_scores = stripe_profile_score(row_means)
            column_scores = stripe_profile_score(column_means)
            features['dark_stripe_density'] = float(max(row_scores[0], column_scores[0]))
            features['dark_stripe_frequency'] = float(max(row_scores[1], column_scores[1]))
            features['dark_stripe_repeatability'] = float(max(row_scores[2], column_scores[2]))

            # 扫描不稳定判据族（横向断裂线 + 全宽黑条纹，"马赛克"状形态）。
            # 在原始灰度(0-1)上统计：min-max 拉伸会抹掉绝对亮度，
            # 使"整行接近纯黑"这一信号失真。
            raw01 = np.asarray(source_image.convert('L'), dtype=np.float32) / 255.0
            raw_row_median = np.median(raw01, axis=1)
            raw_row_mean = raw01.mean(axis=1)

            # 1) 全宽黑条纹：行中位数接近纯黑的行占比。
            features['black_stripe_row_ratio'] = float(np.mean(raw_row_median < 0.08))

            # 2) 横向断裂行：行垂直梯度远高于全图中位数的行占比
            #    （断裂线在图像上表现为个别行突然出现强水平边）。
            row_gy = np.abs(np.diff(raw01, axis=0)).mean(axis=1)
            features['jump_row_ratio'] = float(np.mean(row_gy > 3.0 * (np.median(row_gy) + 1e-20)))

            # 3) 最大行间跳变：相邻行中位数的最大突变幅度。
            raw_row_jump = np.abs(np.diff(raw_row_median))
            features['row_median_jump_max'] = float(raw_row_jump.max()) if len(raw_row_jump) else 0.0

            # 4) 条纹自相关峰：行中位数序列在滞后 8~H/2 范围内的最大自相关，
            #    刻画"马赛克"状重复条纹的周期结构（不稳定会破坏原子晶格的规则周期）。
            rm_centered = raw_row_median - raw_row_median.mean()
            ac = np.correlate(rm_centered, rm_centered, mode='full')[len(rm_centered) - 1:]
            ac = ac / (ac[0] + 1e-20)
            if len(ac) > 16:
                seg = ac[8:len(ac) // 2]
                features['stripe_autocorr_peak'] = float(seg.max()) if len(seg) else 0.0
            else:
                features['stripe_autocorr_peak'] = 0.0

            if features['blue_background_fraction'] >= 0.20:
                color_span = rgb.max(axis=2) - rgb.min(axis=2)
                non_blue = (blue_dominance < 0.03) & (color_span < 0.18)
                non_blue_row = non_blue.mean(axis=1)
                non_blue_column = non_blue.mean(axis=0)
                color_row_scores = stripe_profile_score(non_blue_row)
                color_column_scores = stripe_profile_score(non_blue_column)
                features['non_blue_line_density'] = float(
                    max(color_row_scores[0], color_column_scores[0])
                )
                features['non_blue_line_frequency'] = float(
                    max(color_row_scores[1], color_column_scores[1])
                )
                features['non_blue_line_repeatability'] = float(
                    max(color_row_scores[2], color_column_scores[2])
                )

            # 每行亮度重心的变化，能反映整体弯曲和扭转趋势。
            weights = normalized + 1e-6
            centers = (weights * np.arange(weights.shape[1])).sum(axis=1) / weights.sum(axis=1)
            if len(centers) > 2:
                row_positions = np.linspace(-1.0, 1.0, len(centers))
                slope = np.polyfit(row_positions, centers / weights.shape[1], 2)
                features['drift_score'] = float(abs(slope[0]) + abs(slope[1]))

            features['shape_complexity'] = float(
                np.mean(np.abs(np.diff(normalized, axis=0))) +
                np.mean(np.abs(np.diff(normalized, axis=1)))
            )

            # 保留粗粒度空间形状，让模型能从人工挑选的针尖样本中学习相似轮廓。
            from PIL import Image as PILImage
            thumbnail = PILImage.fromarray((normalized * 255).astype(np.uint8))
            thumbnail = thumbnail.resize((16, 16), PILImage.Resampling.BILINEAR)
            thumbnail_features = np.asarray(thumbnail, dtype=np.float32).reshape(-1) / 255.0
            for index, value in enumerate(thumbnail_features):
                features[f'shape_pixel_{index:03d}'] = float(value)
        except Exception as error:
            print(f"图像特征提取错误 {image_path}: {error}")

        return features
    
    def _extract_basic_features(self, params: Dict) -> Dict:
        """提取基础特征"""
        features = {}
        
        scan_pixels = params.get('SCAN_PIXELS', '256 256')
        features['scan_pixels'] = float(scan_pixels.split()[0]) if scan_pixels else 256.0
        
        # SCAN_RANGE 前两个数值分别为 x 方向与 y 方向的扫描范围
        scan_range = params.get('SCAN_RANGE', '2.000000E-7 2.000000E-7')
        scan_values = []
        for token in str(scan_range).split():
            try:
                scan_values.append(float(token))
            except ValueError:
                break
            if len(scan_values) == 2:
                break
        scan_range_x = scan_values[0] if scan_values else 2e-7
        scan_range_y = scan_values[1] if len(scan_values) > 1 else scan_range_x
        features['scan_range_x'] = scan_range_x
        features['scan_range_y'] = scan_range_y
        
        bias = params.get('BIAS', '-1.500E+0')
        features['bias'] = float(bias) if bias else -1.5
        
        rec_temp = params.get('REC_TEMP', '290.0')
        features['rec_temp'] = float(rec_temp) if rec_temp else 290.0
        
        acq_time = params.get('ACQ_TIME', '81.1')
        features['acq_time'] = float(acq_time) if acq_time else 81.1
        
        return features
    
    def _extract_z_controller_features(self, z_ctrl: Dict) -> Dict:
        """提取Z控制器特征"""
        features = {}
        
        setpoint = z_ctrl.get('setpoint', '1.000E-10 A')
        features['set_point_current'] = float(setpoint.split()[0]) if setpoint else 1e-10
        
        return features
    
    def get_feature_names(self) -> List[str]:
        """获取特征名称列表"""
        return self.feature_names
    
    def get_feature_dimension(self) -> int:
        """获取特征维度"""
        return len(self.feature_names)