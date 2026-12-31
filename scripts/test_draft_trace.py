import sqlite3
from draft_trace import analyze, intersect, ms

assert ms([(0, 2), (1, 4), (5, 6)]) == 5e-6
assert intersect([(0, 2), (3, 6)], [(1, 5)]) == [(1, 2), (3, 5)]
db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE StringIds(id,value);
INSERT INTO StringIds VALUES (1,'ncclDevKernel'),(2,'ampere_bf16_gemm'),(3,'cudaLaunchKernel');
CREATE TABLE NVTX_EVENTS(start,end,globalTid,text,textId);
INSERT INTO NVTX_EVENTS VALUES (0,10000000,1,'VIME/target_send',NULL),(100,8500000,2,'VIME/train',NULL);
CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,correlationId,nameId);
INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1000,2000,1,11,3),(3000,4000,2,12,3),(5000,6000,1,13,3);
CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,correlationId,demangledName,deviceId,globalPid,streamId);
INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
(1000000,5000000,11,1,0,0,10),(3000000,8000000,12,2,0,0,20),(4000000,6000000,13,1,0,0,30);
""")
r = analyze(db)
assert r["target_wall"] == 10 and r["nccl_in_target"] == 5
assert r["gemm"] == 5 and r["nccl_x_gemm"] == 3
