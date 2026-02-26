# -*- coding: utf-8 -*-
# FBC GPU implementation (PyTorch) with neighborhood pruning and CPU fallback helpers
import os
import numpy as np
from typing import TYPE_CHECKING
import itertools
from collections import defaultdict
import torch  
from scipy.spatial import cKDTree
from functools import lru_cache
from time import perf_counter

# dipy imports used by helpers and CPU fallback
from dipy.tracking.streamline import Streamlines
from dipy.tracking.fbcmeasures import FBCMeasures
from dipy.denoise.enhancement_kernel import EnhancementKernel


@lru_cache(maxsize=8)
def get_enhancement_kernel(D33=0.8, D44=0.02, t=0.5):
    """缓存 EnhancementKernel，避免重复构建 LUT（较耗时）。"""
    return EnhancementKernel(D33, D44, t)




class FBCMeasuresGPU:
    """
    GPU 版 FBC（PyTorch/CUDA），使用立方邻域剪枝，仅累加 LUT 有效支持内的点对。
    接口基本对齐 dipy.tracking.fbcmeasures.FBCMeasures 的核心方法：
    - get_points_rfbc_thresholded(threshold, emphasis=.5, verbose=False)
    成员：
    - streamline_points: (num_fibers, max_len, 3) numpy 数组（含 NaN 填充）
    - streamline_length: (num_fibers,) 每根流线的长度
    - streamlines_lfbc:  (num_fibers, max_len) 每点 LFBC（末点为 NaN）
    - streamlines_rfbc:  (num_fibers,) 每根流线 RFBC
    """
    def __init__(self, streamlines, kernel, min_fiberlength=10, max_windowsize=7, verbose=False, device=None, dtype=torch.float32):
        if torch is None:
            raise RuntimeError("未检测到 PyTorch，请安装后再试。")
        if not torch.cuda.is_available():
            raise RuntimeError("未检测到可用的 CUDA/GPU。")
        self.verbose = verbose
        self.max_windowsize = max_windowsize
        self.device = torch.device("cuda:1") if device is None else (torch.device(device) if not isinstance(device, torch.device) else device)
        self.dtype = dtype

        # 预处理：过滤过短流线
        py_streamlines = [np.asarray(sl, dtype=np.float64) for sl in streamlines]
        lengths = np.array([sl.shape[0] for sl in py_streamlines], dtype=np.int32)
        if lengths.size == 0:
            raise ValueError("输入流线为空。")
        if lengths.min() < min_fiberlength:
            py_streamlines = [sl for sl in py_streamlines if sl.shape[0] >= min_fiberlength]
            lengths = np.array([sl.shape[0] for sl in py_streamlines], dtype=np.int32)
        num_fibers = len(py_streamlines)
        if num_fibers == 0:
            raise ValueError("没有足够长度的流线供 FBC 计算。")
        self.streamline_length = lengths
        max_len = lengths.max()

        # LUT (某些版本返回 memoryviewslice)
        lut_np = np.asarray(kernel.get_lookup_table())
        self.N = lut_np.shape[2]
        self.hn = int((self.N - 1) // 2)
        self.lut = torch.as_tensor(lut_np, device=self.device, dtype=self.dtype)
        self.A = lut_np.shape[0]
        self.N3 = self.N * self.N * self.N
        self.lut_flat = torch.as_tensor(lut_np.reshape(self.A * self.A, self.N3), device=self.device, dtype=self.dtype)

        # 方向集
        ori_np = np.asarray(kernel.get_orientations(), dtype=np.float64)
        self._ori_tree = cKDTree(ori_np)
        self._ori = ori_np

        # Pad 到统一长度 (num_fibers, max_len, 3)
        streamlines_pad = np.full((num_fibers, max_len, 3), np.nan, dtype=np.float64)
        for i, sl in enumerate(py_streamlines):
            streamlines_pad[i, :sl.shape[0]] = sl
        self.streamline_points = streamlines_pad

        # 有效点 mask (排除末尾点)
        valid_mask = np.zeros((num_fibers, max_len), dtype=bool)
        for i in range(num_fibers):
            L = lengths[i]
            if L > 1:
                valid_mask[i, :L-1] = True
        self._flat_ids = np.argwhere(valid_mask)  # [K,2]
        K = self._flat_ids.shape[0]
        pts_np = streamlines_pad[valid_mask]  # [K,3]

        # 向量化切线
        p_idx_f = self._flat_ids[:, 0]
        p_idx_p = self._flat_ids[:, 1]
        p_cur = streamlines_pad[p_idx_f, p_idx_p]
        p_next = streamlines_pad[p_idx_f, p_idx_p + 1]
        tangents_np = p_next - p_cur
        nrm = np.linalg.norm(tangents_np, axis=1, keepdims=True) + 1e-12
        tangents_np = tangents_np / nrm

        # 方向索引
        _, ang_idx = self._ori_tree.query(tangents_np, k=1)
        ang_idx = ang_idx.astype(np.int64)

        # 候选对生成
        rcoords = np.rint(pts_np).astype(np.int32)
        fiber_ids = self._flat_ids[:, 0].astype(np.int32)
        USE_GPU_PAIR = (K > 1500)
        t_pair_start = perf_counter()
        if USE_GPU_PAIR:
            rc = torch.as_tensor(rcoords, device=self.device, dtype=torch.int16)
            fi_t = torch.as_tensor(fiber_ids, device=self.device, dtype=torch.int32)
            block = 2048
            cand_i_parts = []
            cand_j_parts = []
            for s in range(0, K, block):
                e = min(K, s + block)
                sub = rc[s:e]
                diff = sub[:, None, :] - rc[None, :, :]
                mask = (diff.abs() <= self.hn).all(dim=2)
                same_fiber = (fi_t[None, :] == fi_t[s:e, None])
                mask &= ~same_fiber
                bi, bj = mask.nonzero(as_tuple=True)
                if bi.numel():
                    cand_i_parts.append((bi + s).to(torch.int64))
                    cand_j_parts.append(bj.to(torch.int64))
            if cand_i_parts:
                cand_i = torch.cat(cand_i_parts)
                cand_j = torch.cat(cand_j_parts)
            else:
                cand_i = torch.empty(0, dtype=torch.int64, device=self.device)
                cand_j = torch.empty(0, dtype=torch.int64, device=self.device)
        else:
            cell_map = defaultdict(list)
            for ii in range(K):
                cell_map[tuple(rcoords[ii])] .append(ii)
            cube_offsets = np.array(list(itertools.product(range(-self.hn, self.hn + 1),
                                                           range(-self.hn, self.hn + 1),
                                                           range(-self.hn, self.hn + 1))), dtype=np.int16)
            cand_i_list, cand_j_list = [], []
            for ii in range(K):
                cx, cy, cz = rcoords[ii]
                for off in cube_offsets:
                    key = (int(cx + off[0]), int(cy + off[1]), int(cz + off[2]))
                    if key not in cell_map:
                        continue
                    for jj in cell_map[key]:
                        if jj == ii or fiber_ids[jj] == fiber_ids[ii]:
                            continue
                        cand_i_list.append(ii)
                        cand_j_list.append(jj)
            cand_i = torch.as_tensor(cand_i_list, dtype=torch.int64, device=self.device)
            cand_j = torch.as_tensor(cand_j_list, dtype=torch.int64, device=self.device)
        t_pair = (perf_counter() - t_pair_start) * 1000.0
        if self.verbose:
            print(f"[FBC GPU] 候选对生成: {cand_i.numel()} 对 (K={K}, GPU生成={USE_GPU_PAIR}) 耗时={t_pair:.1f} ms")
        if cand_i.numel() == 0:
            streamline_scores = np.full((num_fibers, max_len), np.nan, dtype=np.float64)
            self.streamlines_lfbc = streamline_scores
            self.streamlines_rfbc = self._compute_rfbc(lengths, streamline_scores, max_windowsize)
            return

        # 准备张量
        pts = torch.as_tensor(pts_np, device=self.device, dtype=self.dtype)
        ang_t = torch.as_tensor(ang_idx, device=self.device, dtype=torch.long)
        ci = cand_i.to(torch.long)
        cj = cand_j.to(torch.long)

        # 位移 + 索引
        d = pts[ci] - pts[cj]
        offset = torch.trunc(d + 0.5).to(torch.int32)
        valid = ((offset[:, 0] >= -self.hn) & (offset[:, 0] <= self.hn) &
                 (offset[:, 1] >= -self.hn) & (offset[:, 1] <= self.hn) &
                 (offset[:, 2] >= -self.hn) & (offset[:, 2] <= self.hn))
        if self.verbose:
            ratio = valid.float().mean().item() if valid.numel() else 0.0
            print(f"[FBC GPU] 有效位移比例={ratio:.3f}")
        if valid.sum() == 0:
            streamline_scores = np.full((num_fibers, max_len), np.nan, dtype=np.float64)
            self.streamlines_lfbc = streamline_scores
            self.streamlines_rfbc = self._compute_rfbc(lengths, streamline_scores, max_windowsize)
            return

        ci = ci[valid]; cj = cj[valid]; offset = offset[valid]
        hx = (self.hn + offset[:, 0]).to(torch.int64)
        hy = (self.hn + offset[:, 1]).to(torch.int64)
        hz = (self.hn + offset[:, 2]).to(torch.int64)
        ai = ang_t[ci]; aj = ang_t[cj]
        pair_idx = ai * self.A + aj
        N = self.N
        flat_offset = hx * (N * N) + hy * N + hz
        val = self.lut_flat[pair_idx, flat_offset]
        accum = torch.zeros((K,), device=self.device, dtype=self.dtype)
        accum.index_add_(0, ci, val)

        streamline_scores = np.full((num_fibers, max_len), np.nan, dtype=np.float64)
        scores_cpu = accum.detach().to("cpu").double().numpy()
        for idx, (fi, pi) in enumerate(self._flat_ids):
            streamline_scores[fi, pi] = scores_cpu[idx]
        self.streamlines_lfbc = streamline_scores
        self.streamlines_rfbc = self._compute_rfbc(lengths, streamline_scores, max_windowsize)

    def get_points_rfbc_thresholded(self, threshold, emphasis=.5, verbose=False):
        lfbc = self.streamlines_lfbc
        rfbc = self.streamlines_rfbc

        # 全 NaN 保护
        if lfbc is None or np.all(np.isnan(lfbc)):
            if (verbose or self.verbose):
                print("[FBC GPU] LFBC 全为 NaN，返回空结果")
            return [], [], []
        if rfbc is None or np.all(np.isnan(rfbc)):
            if (verbose or self.verbose):
                print("[FBC GPU] RFBC 全为 NaN，返回空结果")
            return [], [], []

        if verbose or self.verbose:
            med = float(np.nanmedian(rfbc))
            mean = float(np.nanmean(rfbc))
            mn = float(np.nanmin(rfbc))
            mx = float(np.nanmax(rfbc))
            print(f"median RFBC: {med:.4f}  mean: {mean:.4f}  min: {mn:.4f}  max: {mx:.4f}")

        finite_mask = np.isfinite(lfbc)
        if not finite_mask.any():
            if (verbose or self.verbose):
                print("[FBC GPU] 没有有限 LFBC 数值")
            return [], [], []

        sub = lfbc[finite_mask]
        minval = sub.min(); maxval = sub.max()
        if (not np.isfinite(minval)) or (not np.isfinite(maxval)) or maxval == minval:
            lfbc_log = np.zeros_like(lfbc, dtype=np.float64)
        else:
            lfbc_log = np.log((lfbc - minval) / (maxval - minval + 1e-9) + emphasis)
            finite_log = lfbc_log[np.isfinite(lfbc_log)]
            if finite_log.size:
                lmin = finite_log.min(); lmax = finite_log.max()
                if lmax != lmin:
                    lfbc_log = (lfbc_log - lmin) / (lmax - lmin + 1e-12)
                else:
                    lfbc_log = np.zeros_like(lfbc_log)
            else:
                lfbc_log = np.zeros_like(lfbc_log)

        x = np.linspace(0, 1, num=4)
        r = np.array([1, 1, 0, 0]); g = np.array([1, 0, 0, 1]); b = np.array([0, 0, 1, 1])
        fr = np.interp; fg = np.interp; fb = np.interp

        streamline_out, color_out, rfbc_out = [], [], []
        for i in range(rfbc.shape[0]):
            score = rfbc[i]
            if (not np.isfinite(score)) or (score <= threshold):
                continue
            fiber = np.array(self.streamline_points[i], dtype=np.float64)
            fiber = fiber[0:self.streamline_length[i]-1]
            if fiber.size == 0:
                continue
            streamline_out.append(fiber)
            rfbc_out.append(float(score))

            lcolors = lfbc_log[i][0:self.streamline_length[i]-1]
            rr = fr(lcolors, x, r, left=0, right=0)
            gg = fg(lcolors, x, g, left=0, right=0)
            bb = fb(lcolors, x, b, left=0, right=0)
            color_out.append(np.transpose([rr, gg, bb]).tolist())

        return streamline_out, color_out, rfbc_out

    @staticmethod
    def _compute_rfbc(streamlines_length, streamline_scores, max_windowsize=7):
        # 全 NaN 保护
        if streamline_scores is None or np.all(np.isnan(streamline_scores)):
            return np.full(streamlines_length.shape, np.nan, dtype=np.float64)

        int_length = int(min(np.amin(streamlines_length), max_windowsize))
        if int_length <= 0:
            return np.full(streamlines_length.shape, np.nan, dtype=np.float64)

        def row_fn(row):
            x = row[~np.isnan(row)]
            if x.size == 0:
                return np.nan
            return FBCMeasuresGPU._min_moving_average(x, int_length)

        int_value = np.apply_along_axis(row_fn, 1, streamline_scores)

        def row_avg_nonneg(row):
            x = row[~np.isnan(row)]
            if x.size == 0:
                return np.nan  # 行完全无值
            y = x[x >= 0]
            if y.size == 0:
                return 0.0  # 没有非负值 => 计为 0，避免 NaN 扩散
            return float(np.mean(y))

        avg_rows = np.apply_along_axis(row_avg_nonneg, 1, streamline_scores)
        # 若全 NaN 或全 0，则不归一化
        if np.all(np.isnan(avg_rows)) or np.all(avg_rows == 0):
            return int_value
        avg_total = np.nanmean(avg_rows)
        if (not np.isfinite(avg_total)) or avg_total == 0:
            return int_value
        return int_value / avg_total

    @staticmethod
    def _min_moving_average(a, n):
        if a.size < n:
            return np.nanmean(a) if a.size > 0 else np.nan
        c = np.cumsum(a[a >= 0])
        if c.size < n:
            return np.nanmean(a[a >= 0]) if (a >= 0).any() else np.nan
        c[n:] = c[n:] - c[:-n]
        return np.nanmin(c[n-1:] / n)

#

def clean_streamlines_with_fbc(streamlines_input, verbose=False,
                               fbc_num_threads=None,
                               compress_tol=1.0, max_points=32,
                               kernel_params=(0.8, 0.02, 0.5),
                               use_gpu=False):
    """
    使用 FBC 清洗；use_gpu=True 时调用 GPU 版（若可用，否则回退 CPU）。
    """
    if len(streamlines_input) <= 3:
        if verbose:
            print(f"流线数量太少 ({len(streamlines_input)}个)，跳过FBC清洗")
        return streamlines_input

    streamlines_input = [sl for sl in streamlines_input if len(sl) >= 13]
    if len(streamlines_input) == 0:
        return []

    try:
        streamlines_for_fbc = Streamlines(streamlines_input)
        lengths = np.array([len(sl) for sl in streamlines_for_fbc])
        median_length = np.median(lengths)
        min_length = np.min(lengths)

        if verbose:
            print(f"压缩后长度统计: 最小={min_length}, 中位数={median_length}, 最大={np.max(lengths)}")

        D33_2, D44_2, t_2 = kernel_params
        k2 = get_enhancement_kernel(D33_2, D44_2, t_2)

        # 选择后端
        fbc_obj = None
        if use_gpu and torch is not None:
            try:
                fbc_obj = FBCMeasuresGPU(streamlines_for_fbc, k2, verbose=verbose)
                if verbose:
                    print("使用 GPU FBC 后端")
            except Exception as e:
                if verbose:
                    print(f"GPU FBC 初始化失败，回退 CPU: {e}")
                fbc_obj = FBCMeasures(streamlines_for_fbc, k2, num_threads=fbc_num_threads)
        else:
            print("使用 CPU FBC 后端")
            fbc_obj = FBCMeasures(streamlines_for_fbc, k2, num_threads=fbc_num_threads)

        with np.errstate(divide='ignore', invalid='ignore'):
            fbc_sl_thres2, _, _ = fbc_obj.get_points_rfbc_thresholded(
                0.3, emphasis=0.05, verbose=False)

        if len(fbc_sl_thres2) == 0:
            if verbose:
                print("FBC清洗后没有剩余流线，返回原始流线")
            return streamlines_input

        # 有效性检查
        for sl in fbc_sl_thres2:
            if np.any(np.isnan(sl)) or np.any(np.isinf(sl)):
                if verbose:
                    print("FBC清洗结果包含无效值，返回原始流线")
                return streamlines_input

        # 二次长度过滤
        length_threshold = max(10, min_length * 0.7)
        filtered_streamlines = [sl for sl in fbc_sl_thres2 if len(sl) >= length_threshold]

        if len(filtered_streamlines) < max(3, 0.1 * len(streamlines_input)):
            if verbose:
                print(f"长度过滤后过少 ({len(filtered_streamlines)}个)，放宽阈值")
            fbc_sl_thres2, _, _ = fbc_obj.get_points_rfbc_thresholded(0.1, emphasis=0.1, verbose=False)
            filtered_streamlines = fbc_sl_thres2

        if len(filtered_streamlines) == 0:
            if verbose:
                print("过滤后没有剩余流线，返回原始流线")
            return streamlines_input

        if verbose:
            avg_len_before = np.mean(lengths)
            avg_len_after = np.mean([len(sl) for sl in filtered_streamlines])
            print(f"清洗前后流线数量: {len(streamlines_input)} -> {len(filtered_streamlines)}")
            print(f"清洗前后平均长度: {avg_len_before:.1f} -> {avg_len_after:.1f}")

        return filtered_streamlines

    except Exception as e:
        print(f"FBC清洗过程中出错: {e}")
    return streamlines_input


def is_gpu_available():
    """返回是否可用的 CUDA/GPU 环境（以及 PyTorch 是否可用）。"""
    return (torch is not None) and torch.cuda.is_available()


__all__ = [
    "FBCMeasuresGPU",
    "clean_streamlines_with_fbc",
    "get_enhancement_kernel",
    "is_gpu_available",
]