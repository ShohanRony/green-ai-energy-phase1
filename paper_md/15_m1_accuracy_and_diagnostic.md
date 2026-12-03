# 15. M1 accuracy and diagnostic

Self-contained source file for the paper-writing assistant (Bohrium). All content below is copied
verbatim from the repo (`green-ai-energy-phase1`) at commit `2044c1cecf3db09cbb8b2533fb24889f87d7fb65`
unless inside a section explicitly marked **AUTHOR/REVIEW NOTE** or **UNREGISTERED DIAGNOSTIC:
interpretation only**. Every table or verbatim block is followed by a `Source:` line. The M1
machine is referred to throughout as "a borrowed MacBook Air M1" — no location or address is
given anywhere in this file.

---

## 15.1 M1 accuracy vs x86

| model | state | M1 accuracy % | x86 accuracy % | diff (pp) |
|---|---|---|---|---|
| resnet18 | fp32 | 93.09 | 93.09 | +0.000 |
| resnet18 | int8 | 93.20 | 93.12 | +0.080 |
| resnet18 | pruned30 | 64.82 | 64.82 | +0.000 |
| resnet18 | pruned30_bnrecal | 86.56 | 86.56 | +0.000 |
| resnet18 | pruned50 | 17.61 | 17.61 | +0.000 |
| resnet18 | pruned50_bnrecal | 71.01 | 71.02 | -0.010 |
| resnet18 | pruned70 | 10.35 | 10.35 | +0.000 |
| resnet18 | pruned70_bnrecal | 17.13 | 17.12 | +0.010 |
| mobilenet_v3_small | fp32 | 86.44 | 86.45 | -0.010 |
| mobilenet_v3_small | int8 | FAILED | 0.8389 | - |
| mobilenet_v3_small | pruned30 | 17.16 | 17.16 | +0.000 |
| mobilenet_v3_small | pruned30_bnrecal | 18.94 | 18.93 | +0.010 |
| mobilenet_v3_small | pruned50 | 10.00 | 10.00 | +0.000 |
| mobilenet_v3_small | pruned50_bnrecal | 10.00 | 10.00 | +0.000 |
| mobilenet_v3_small | pruned70 | 10.00 | 10.00 | +0.000 |
| mobilenet_v3_small | pruned70_bnrecal | 10.00 | 10.00 | +0.000 |
| efficientnet_b0 | fp32 | 88.87 | 88.87 | +0.000 |
| efficientnet_b0 | int8 | 87.11 | 87.18 | -0.070 |
| efficientnet_b0 | pruned30 | 60.30 | 60.29 | +0.010 |
| efficientnet_b0 | pruned30_bnrecal | 78.09 | 78.11 | -0.020 |
| efficientnet_b0 | pruned50 | 13.33 | 13.35 | -0.020 |
| efficientnet_b0 | pruned50_bnrecal | 46.28 | 46.28 | +0.000 |
| efficientnet_b0 | pruned70 | 10.00 | 10.00 | +0.000 |
| efficientnet_b0 | pruned70_bnrecal | 10.10 | 10.10 | +0.000 |

Source: `results_m1_accuracy/summary.csv` vs `results_accuracy/summary.csv` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

No flagged differences > 0.5 percentage points; largest magnitude is efficientnet_b0 int8 at
-0.070 pp.

---

## 15.2 MobileNetV3-Small INT8 error, full, verbatim

```
Exception type: RuntimeError
Exception message: The following operation failed in the TorchScript interpreter.
Traceback of TorchScript, serialized code (most recent call last):
  File "code/__torch__/torch/fx/graph_module.py", line 450, in forward
    _93 = annotate(float, features_8_scale_0)
    _94 = annotate(int, features_8_zero_point_0)
    add_9 = ops.quantized.add(features_8_block_3_0, features_7_block_3_0, _93, _94)
            ~~~~~~~~~~~~~~~~~ <--- HERE
    features58 = self.features
    _92 = getattr(features58, "9")

Traceback of TorchScript, original code (most recent call last):
  File "<eval_with_key>.5", line 96, in forward
    features_8_scale_0 = self.features_8_scale_0
    features_8_zero_point_0 = self.features_8_zero_point_0
    add_9 = torch.ops.quantized.add(features_8_block_3_0, features_7_block_3_0, features_8_scale_0, features_8_zero_point_0);  features_8_block_3_0 = features_7_block_3_0 = features_8_scale_0 = features_8_zero_point_0 = None
            ~~~~~~~~~~~~~~~~~~~~~~~ <--- HERE
    features_9_block_0_0 = getattr(getattr(getattr(self.features, "9").block, "0"), "0")(add_9);  add_9 = None
    features_9_block_0_2 = getattr(getattr(getattr(self.features, "9").block, "0"), "2")(features_9_block_0_0);  features_9_block_0_0 = None
RuntimeError: createStatus == pytorch_qnnp_status_success INTERNAL ASSERT FAILED at "/Users/runner/work/pytorch/pytorch/pytorch/aten/src/ATen/native/quantized/cpu/BinaryOps.cpp":206, please report a bug to PyTorch. failed to create QNNPACK Add operator


Full traceback:
Traceback (most recent call last):
  File "/Users/shohan/green-ai-m1/m1_scripts/eval_m1.py", line 144, in main
    out = model(x)
          ^^^^^^^^
  File "/Users/shohan/green-ai-m1/venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1751, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/Users/shohan/green-ai-m1/venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1762, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
RuntimeError: The following operation failed in the TorchScript interpreter.
Traceback of TorchScript, serialized code (most recent call last):
  File "code/__torch__/torch/fx/graph_module.py", line 450, in forward
    _93 = annotate(float, features_8_scale_0)
    _94 = annotate(int, features_8_zero_point_0)
    add_9 = ops.quantized.add(features_8_block_3_0, features_7_block_3_0, _93, _94)
            ~~~~~~~~~~~~~~~~~ <--- HERE
    features58 = self.features
    _92 = getattr(features58, "9")

Traceback of TorchScript, original code (most recent call last):
  File "<eval_with_key>.5", line 96, in forward
    features_8_scale_0 = self.features_8_scale_0
    features_8_zero_point_0 = self.features_8_zero_point_0
    add_9 = torch.ops.quantized.add(features_8_block_3_0, features_7_block_3_0, features_8_scale_0, features_8_zero_point_0);  features_8_block_3_0 = features_7_block_3_0 = features_8_scale_0 = features_8_zero_point_0 = None
            ~~~~~~~~~~~~~~~~~~~~~~~ <--- HERE
    features_9_block_0_0 = getattr(getattr(getattr(self.features, "9").block, "0"), "0")(add_9);  add_9 = None
    features_9_block_0_2 = getattr(getattr(getattr(self.features, "9").block, "0"), "2")(features_9_block_0_0);  features_9_block_0_0 = None
RuntimeError: createStatus == pytorch_qnnp_status_success INTERNAL ASSERT FAILED at "/Users/runner/work/pytorch/pytorch/pytorch/aten/src/ATen/native/quantized/cpu/BinaryOps.cpp":206, please report a bug to PyTorch. failed to create QNNPACK Add operator

```

Source: `results_m1_accuracy/mobilenet_v3_small_int8_error.txt` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

---

## 15.3 Deployability on M1: INT8 as % of FP32 (computed, script inline)

```python
import csv
m1 = {}
with open('results_m1_accuracy/summary.csv') as f:
    for row in csv.DictReader(f):
        m1[(row['model'], row['state'])] = row
for model in ['resnet18', 'mobilenet_v3_small', 'efficientnet_b0']:
    fp32 = m1.get((model, 'fp32'))
    int8 = m1.get((model, 'int8'))
    if int8 and int8.get('status') == 'FAILED':
        print(f'{model}: INT8 FAILED on M1, no deployability % computable')
        continue
    fp32a = float(fp32['accuracy']); int8a = float(int8['accuracy'])
    pct = int8a / fp32a * 100
    print(f'{model}: INT8/FP32 = {int8a:.4f}/{fp32a:.4f} = {pct:.3f}% of FP32')
```

Output:

```
resnet18: INT8/FP32 = 0.9320/0.9309 = 100.118% of FP32
mobilenet_v3_small: INT8 FAILED on M1, no deployability % computable
efficientnet_b0: INT8/FP32 = 0.8711/0.8887 = 98.020% of FP32
```

Source: computed from `results_m1_accuracy/summary.csv` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

resnet18 INT8 exceeds its own FP32 accuracy on M1 (100.118%); efficientnet_b0 INT8 is 98.020% of
its own FP32 (passes the registered 99% deployability rule only if a small margin below 99% is
tolerated — reported as computed, not rounded to pass). mobilenet_v3_small INT8 cannot be judged
on M1 at all (structural failure, 15.2 above).

---

## 15.4 UNREGISTERED DIAGNOSTIC: interpretation only

Everything in this section 15.4 is an unregistered, exploratory diagnostic — not part of any
confirmatory analysis, not deposited as confirmatory data. It is reported for interpretation
only.

### `diag_fp32_out.txt`, full, verbatim

```
=== (a) default (4 threads) ===
resnet18: 183.2518 images/s
mobilenet_v3_small: 32.7674 images/s
efficientnet_b0: 11.8783 images/s

=== (b) torch.set_flush_denormal(True) (4 threads) ===
resnet18: 183.5014 images/s
mobilenet_v3_small: 31.8454 images/s
efficientnet_b0: 11.6606 images/s

=== (c) torch.set_num_threads(1) ===
resnet18: 154.1594 images/s
mobilenet_v3_small: 186.1007 images/s
efficientnet_b0: 62.7312 images/s

=== Summary table (images/s) ===
arch                      a_default   b_flush_denormal    c_1thread
resnet18                   183.2518           183.5014     154.1594
mobilenet_v3_small          32.7674            31.8454     186.1007
efficientnet_b0             11.8783            11.6606      62.7312

=== (d) profiler: top 10 ops by self CPU time, default setting only ===

-- resnet18 --
--------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  
                            Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg    # of Calls  
--------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  
      aten::_slow_conv2d_forward        76.34%     210.534ms        77.19%     212.871ms     212.871us          1000  
                aten::clamp_min_        10.43%      28.772ms        10.43%      28.772ms      33.849us           850  
         aten::native_batch_norm         7.11%      19.606ms         7.57%      20.890ms      20.890us          1000  
                      aten::add_         1.15%       3.185ms         1.15%       3.185ms       7.962us           400  
                     aten::empty         0.80%       2.207ms         0.80%       2.207ms       0.276us          8000  
                         forward         0.77%       2.129ms       100.00%     275.775ms       5.515ms            50  
              aten::_convolution         0.73%       2.020ms        78.09%     215.360ms     215.360us          1000  
    aten::_batch_norm_impl_index         0.35%     976.940us         8.06%      22.220ms      22.220us          1000  
                aten::batch_norm         0.34%     948.316us         8.40%      23.168ms      23.168us          1000  
                      aten::view         0.28%     778.190us         0.28%     778.190us       0.741us          1050  
--------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 275.775ms


-- mobilenet_v3_small --
--------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  
                            Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg    # of Calls  
--------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  
      aten::_slow_conv2d_forward        69.82%        1.307s        77.47%        1.450s      12.039us        120450  
                    aten::narrow         6.39%     119.695ms        12.15%     227.427ms       0.960us        236800  
              aten::_convolution         5.57%     104.316ms        97.39%        1.823s     701.157us          2600  
                     aten::slice         3.67%      68.675ms         5.76%     107.732ms       0.455us        236800  
                     aten::empty         2.90%      54.192ms         2.90%      54.192ms       0.217us        249200  
                      aten::view         2.52%      47.149ms         2.52%      47.149ms       0.382us        123400  
                   aten::resize_         2.28%      42.643ms         2.28%      42.643ms       0.354us        120450  
                aten::as_strided         2.09%      39.093ms         2.09%      39.093ms       0.165us        237000  
               aten::thnn_conv2d         1.91%      35.710ms        79.38%        1.486s      12.335us        120450  
         aten::native_batch_norm         1.18%      22.067ms         1.29%      24.183ms      14.225us          1700  
--------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 1.872s


-- efficientnet_b0 --
--------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  
                            Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg    # of Calls  
--------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  
      aten::_slow_conv2d_forward        70.55%        3.740s        78.20%        4.146s      12.307us        336850  
                    aten::narrow         6.36%     337.283ms        12.25%     649.202ms       0.973us        667200  
              aten::_convolution         5.53%     292.972ms        98.17%        5.205s       1.285ms          4050  
                     aten::slice         3.83%     203.198ms         5.88%     311.919ms       0.468us        667200  
                     aten::empty         2.84%     150.560ms         2.84%     150.560ms       0.220us        685700  
                      aten::view         2.51%     133.270ms         2.51%     133.270ms       0.390us        341700  
                   aten::resize_         2.32%     123.115ms         2.32%     123.115ms       0.365us        336850  
                aten::as_strided         2.05%     108.755ms         2.05%     108.755ms       0.163us        667300  
               aten::thnn_conv2d         1.91%     101.511ms        80.11%        4.247s      12.609us        336850  
         aten::native_batch_norm         0.75%      39.523ms         0.80%      42.627ms      17.399us          2450  
--------------------------------  ------------  ------------  ------------  ------------  ------------  ------------  
Self CPU time total: 5.301s

```

Source: `calibration/m1_fp32_diagnostic_20261202/diag_fp32_out.txt` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65

### `backend_config_and_x86_profile.txt`, full, verbatim

```
=== Mac (torch.__config__.show() + backend flags) ===
PyTorch built with:
  - GCC 4.2
  - C++ Version: 201703
  - clang 15.0.0
  - OpenMP 201811
  - LAPACK is enabled (usually provided by MKL)
  - NNPACK is enabled
  - CPU capability usage: NO AVX
  - Build settings: BLAS_INFO=accelerate, BUILD_TYPE=Release, COMMIT_SHA=e2d141dbde55c2a4370fac5165b0561b6af4798b, CXX_COMPILER=/usr/bin/c++, CXX_FLAGS= -fvisibility-inlines-hidden -DUSE_PTHREADPOOL -DNDEBUG -DUSE_KINETO -DLIBKINETO_NOCUPTI -DLIBKINETO_NOROCTRACER -DLIBKINETO_NOXPUPTI=ON -DUSE_PYTORCH_QNNPACK -DAT_BUILD_ARM_VEC256_WITH_SLEEF -DUSE_XNNPACK -DUSE_PYTORCH_METAL_EXPORT -DSYMBOLICATE_MOBILE_DEBUG_HANDLE -DUSE_COREML_DELEGATE -O2 -fPIC -Wall -Wextra -Werror=return-type -Werror=non-virtual-dtor -Werror=braced-scalar-init -Werror=range-loop-construct -Werror=bool-operation -Wnarrowing -Wno-missing-field-initializers -Wno-unknown-pragmas -Wno-unused-parameter -Wno-strict-overflow -Wno-strict-aliasing -Wvla-extension -Wsuggest-override -Wnewline-eof -Winconsistent-missing-override -Winconsistent-missing-destructor-override -Wno-pass-failed -Wno-error=old-style-cast -Wconstant-conversion -Qunused-arguments -fcolor-diagnostics -faligned-new -fno-math-errno -fno-trapping-math -Werror=format -DUSE_MPS -Wno-missing-braces, LAPACK_INFO=accelerate, TORCH_VERSION=2.7.1, USE_CUDA=OFF, USE_CUDNN=OFF, USE_CUSPARSELT=OFF, USE_EIGEN_FOR_BLAS=ON, USE_GFLAGS=OFF, USE_GLOG=OFF, USE_GLOO=ON, USE_MKL=OFF, USE_MKLDNN=OFF, USE_MPI=OFF, USE_NCCL=OFF, USE_NNPACK=ON, USE_OPENMP=ON, USE_ROCM=OFF, USE_ROCM_KERNEL_ASSERT=OFF,

mkldnn False True
nnpack True

=== Laptop x86 venv (torch.__config__.show() + backend flags) ===
PyTorch built with:
  - GCC 11.2
  - C++ Version: 201703
  - Intel(R) oneAPI Math Kernel Library Version 2024.2-Product Build 20240605 for Intel(R) 64 architecture applications
  - Intel(R) MKL-DNN v3.7.1 (Git Hash 8d263e693366ef8db40acc569cc7d8edf644556d)
  - OpenMP 201511 (a.k.a. OpenMP 4.5)
  - LAPACK is enabled (usually provided by MKL)
  - NNPACK is enabled
  - CPU capability usage: AVX2
  - CUDA Runtime 11.8
  - NVCC architecture flags: -gencode;arch=compute_50,code=sm_50;-gencode;arch=compute_60,code=sm_60;-gencode;arch=compute_70,code=sm_70;-gencode;arch=compute_75,code=sm_75;-gencode;arch=compute_80,code=sm_80;-gencode;arch=compute_86,code=sm_86;-gencode;arch=compute_37,code=sm_37;-gencode;arch=compute_90,code=sm_90
  - CuDNN 90.1
  - Magma 2.6.1
  - Build settings: BLAS_INFO=mkl, BUILD_TYPE=Release, COMMIT_SHA=e2d141dbde55c2a4370fac5165b0561b6af4798b, CUDA_VERSION=11.8, CUDNN_VERSION=9.1.0, CXX_COMPILER=/opt/rh/gcc-toolset-11/root/usr/bin/c++, CXX_FLAGS= -D_GLIBCXX_USE_CXX11_ABI=1 -fvisibility-inlines-hidden -DUSE_PTHREADPOOL -DNDEBUG -DUSE_KINETO -DLIBKINETO_NOROCTRACER -DLIBKINETO_NOXPUPTI=ON -DUSE_FBGEMM -DUSE_PYTORCH_QNNPACK -DUSE_XNNPACK -DSYMBOLICATE_MOBILE_DEBUG_HANDLE -O2 -fPIC -Wall -Wextra -Werror=return-type -Werror=non-virtual-dtor -Werror=range-loop-construct -Werror=bool-operation -Wnarrowing -Wno-missing-field-initializers -Wno-unknown-pragmas -Wno-unused-parameter -Wno-strict-overflow -Wno-strict-aliasing -Wno-stringop-overflow -Wsuggest-override -Wno-psabi -Wno-error=old-style-cast -fdiagnostics-color=always -faligned-new -Wno-maybe-uninitialized -fno-math-errno -fno-trapping-math -Werror=format -Wno-stringop-overflow, LAPACK_INFO=mkl, PERF_WITH_AVX=1, PERF_WITH_AVX2=1, TORCH_VERSION=2.7.1, USE_CUDA=ON, USE_CUDNN=ON, USE_CUSPARSELT=1, USE_GFLAGS=OFF, USE_GLOG=OFF, USE_GLOO=ON, USE_MKL=ON, USE_MKLDNN=ON, USE_MPI=OFF, USE_NCCL=1, USE_NNPACK=ON, USE_OPENMP=ON, USE_ROCM=OFF, USE_ROCM_KERNEL_ASSERT=OFF,

mkldnn True True
nnpack True

=== Laptop profiler (CPU, 4 threads, top 5 self-CPU ops, fp32_ts checkpoints, real CIFAR-10 image, batch 1) ===

-- resnet18 --
                            Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg    # of Calls
        aten::mkldnn_convolution        46.81%     104.403ms        47.40%     105.711ms     192.202us           550
      aten::_slow_conv2d_forward        41.05%      91.554ms        41.44%      92.407ms     205.350us           450
         aten::native_batch_norm         2.68%       5.987ms         3.53%       7.883ms       7.883us          1000
                aten::clamp_min_         1.71%       3.812ms         1.71%       3.812ms       4.484us           850
                      aten::add_         1.39%       3.109ms         1.39%       3.109ms       7.773us           400
Self CPU time total: 223.015ms

-- mobilenet_v3_small --
                            Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg    # of Calls
        aten::mkldnn_convolution        34.57%      25.796ms        36.38%      27.147ms      49.358us           550
      aten::_slow_conv2d_forward        13.36%       9.971ms        18.28%      13.637ms       6.652us          2050
         aten::native_batch_norm        10.13%       7.558ms        14.35%      10.704ms       6.297us          1700
              aten::_convolution         6.67%       4.974ms        62.54%      46.665ms      17.948us          2600
                     aten::empty         5.50%       4.105ms         5.50%       4.105ms       0.306us         13400
Self CPU time total: 74.612ms

Conclusion: x86 dispatches most convolutions through aten::mkldnn_convolution
(46.8% resnet18, 34.6% mobilenet_v3_small of self CPU time), with
aten::_slow_conv2d_forward still present for some layers (41.0% and 13.4%
respectively). M1's PyTorch 2.7.1 macOS arm64 wheel has USE_MKLDNN=OFF and
mkldnn.is_available()=False -- there is no oneDNN backend at all on that
build, so every M1 convolution runs via aten::_slow_conv2d_forward,
unconditionally.
```

Source: `calibration/m1_fp32_diagnostic_20261202/backend_config_and_x86_profile.txt` @ 2044c1cecf3db09cbb8b2533fb24889f87d7fb65
