@echo off
rem ============================================================
rem  编译推理框架与基准工具。在 code\ 目录下双击或执行本脚本，
rem  可执行文件输出到上一级目录的 build\。
rem  依赖：MinGW-w64 gcc 在 PATH 中。
rem    run.exe        : 基线构建（-O3 -march=native）
rem    run_base.exe   : 与 run.exe 相同，供 bench_opt.py 做对照
rem    run_prof.exe   : -DPROFILE，逐模块、逐 token 计时
rem    run_verify.exe : -DVERIFY，int8 量化数值校验
rem    run_o0/o2/o3   : 编译选项对比用的三个版本
rem    run_opt.exe    : 提升任务：OpenMP 多线程 + 批量 prefill + 按需反量化词表
rem    bwtest.exe     : 单线程读带宽微基准
rem  说明：-ffp-contract=off 关闭 FMA 合并，保证批量前向与逐 token 前向结果逐位一致。
rem ============================================================
setlocal
pushd "%~dp0"
if not exist "..\build" mkdir "..\build"

echo [1/7] run.exe            (-O3 -march=native)
gcc -O3 -march=native -ffp-contract=off -o ..\build\run.exe run.c win.c -lm || goto :fail

echo [2/7] run_prof.exe       (-DPROFILE)
gcc -O3 -march=native -ffp-contract=off -DPROFILE -o ..\build\run_prof.exe run.c win.c -lm || goto :fail

echo [3/7] run_verify.exe     (-DVERIFY)
gcc -O3 -march=native -ffp-contract=off -DVERIFY -o ..\build\run_verify.exe run.c win.c -lm || goto :fail

echo [4/7] run_o0 / run_o2 / run_o3.exe
gcc -O0 -ffp-contract=off -o ..\build\run_o0.exe run.c win.c -lm || goto :fail
gcc -O2 -ffp-contract=off -o ..\build\run_o2.exe run.c win.c -lm || goto :fail
gcc -O3 -ffp-contract=off -o ..\build\run_o3.exe run.c win.c -lm || goto :fail

echo [5/7] run_opt.exe        (OpenMP + batch prefill)
gcc -O3 -march=native -ffp-contract=off -fopenmp -o ..\build\run_opt.exe run_opt.c win.c -lm || goto :fail

echo [6/7] run_base.exe       (copy of run.exe)
copy /y ..\build\run.exe ..\build\run_base.exe >nul || goto :fail

echo [7/7] bwtest.exe
gcc -O3 -march=native -o ..\build\bwtest.exe ..\bench\bwtest.c || goto :fail

echo done.
popd
echo.
echo 可执行文件在 ..\build 目录下。
exit /b 0

:fail
popd
echo.
echo 编译失败：请确认 gcc（MinGW-w64）已加入 PATH。
exit /b 1
