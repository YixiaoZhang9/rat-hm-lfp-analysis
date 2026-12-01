import numpy as np
from pathlib import Path
from modules.read_trodes_dat import read_trodes_dat

f = Path("/media/yixiao/GL14_RAT_FA/Rat_HM_Ephys/Rat_HM_Ephys_Analysis_R1_2_4/RawData/2/20200918/postsleep/Rat_Hm_Ephys_Rat2_389237_20200918_postsleep.raw/Rat_Hm_Ephys_Rat2_389237_20200918_postsleep.timestamps.dat")
fs = 30000

hdr, ts_data = read_trodes_dat(f)
ts = np.asarray(ts_data[ts_data.dtype.names[0]]).astype(np.int64)
d = np.diff(ts)

print("samples:", len(ts), f"({len(ts) / fs / 60:.1f} min)")
print("first / last timestamp:", ts[0], ts[-1], "| uint32 max:", 2**32 - 1)
print("diff == 1 (normal):    ", np.sum(d == 1))
print("diff > 1  (gaps):      ", np.sum(d > 1))
print("diff == 0 (duplicates):", np.sum(d == 0))
print("diff < 0  (going back):", np.sum(d < 0))

bad = np.nonzero(d <= 0)[0]
for i in bad[:10]:
    print(f"  sample {i} ({i / fs / 60:.2f} min): {ts[i]} -> {ts[i + 1]} (diff {d[i]})")