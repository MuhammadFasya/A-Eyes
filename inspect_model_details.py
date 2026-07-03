"""Check if best_int8.tflite is actually fully INT8 or has float32 I/O with INT8 internals."""
import struct

model_path = r"app\src\main\assets\best_int8.tflite"

with open(model_path, 'rb') as f:
    data = f.read()

type_names = {0: "FLOAT32", 1: "FLOAT16", 2: "INT32", 3: "UINT8", 4: "INT64", 
              5: "STRING", 6: "BOOL", 7: "INT16", 8: "COMPLEX64", 9: "INT8"}

def u32(off): return struct.unpack_from('<I', data, off)[0]
def i32(off): return struct.unpack_from('<i', data, off)[0]
def u16(off): return struct.unpack_from('<H', data, off)[0]
def f32(off): return struct.unpack_from('<f', data, off)[0]
def i64(off): return struct.unpack_from('<q', data, off)[0]

def field(vt, tbl, idx):
    vt_size = u16(vt)
    pos = 4 + idx * 2
    if pos >= vt_size:
        return None
    rel = u16(vt + pos)
    return (tbl + rel) if rel else None

# Parse root
root = u32(0)
mvt = root - i32(root)

# Get subgraph 0
sf_ = field(mvt, root, 2)
sv = sf_ + u32(sf_)
s0p = sv + 4
s0 = s0p + u32(s0p)
s0vt = s0 - i32(s0)

# Get tensors
tf_ = field(s0vt, s0, 0)
tv = tf_ + u32(tf_)
nt = u32(tv)

# Count tensor types across ALL tensors
type_counts = {}
int8_with_quant = 0
float_tensors = 0

for idx in range(nt):
    tp = tv + 4 + idx * 4
    t = tp + u32(tp)
    tvt = t - i32(t)
    
    # Type (field 1) - default is 0 (FLOAT32) if absent
    type_f = field(tvt, t, 1)
    if type_f:
        raw_type = data[type_f]
    else:
        raw_type = 0  # default: FLOAT32
    
    type_name = type_names.get(raw_type, f"UNKNOWN({raw_type})")
    type_counts[type_name] = type_counts.get(type_name, 0) + 1
    
    # Check quantization for INT8 tensors
    if raw_type == 9:  # INT8
        quant_f = field(tvt, t, 4)
        if quant_f:
            q = quant_f + u32(quant_f)
            qvt = q - i32(q)
            sc_f = field(qvt, q, 2)
            if sc_f:
                int8_with_quant += 1

# Get input/output indices
inf_ = field(s0vt, s0, 1)
iv = inf_ + u32(inf_)
iids = [i32(iv + 4 + i*4) for i in range(u32(iv))]

of_ = field(s0vt, s0, 2)
ov = of_ + u32(of_)
oids = [i32(ov + 4 + i*4) for i in range(u32(ov))]

print("=" * 60)
print("TENSOR TYPE DISTRIBUTION ACROSS ALL TENSORS")
print("=" * 60)
for tn, count in sorted(type_counts.items(), key=lambda x: -x[1]):
    print(f"  {tn}: {count}")
print(f"  INT8 tensors with quantization params: {int8_with_quant}")
print()

# Now check a few internal INT8 tensors for their quant params
print("=" * 60)
print("SAMPLE INT8 INTERNAL TENSORS (for quant params)")
print("=" * 60)
count = 0
for idx in range(nt):
    if count >= 3:
        break
    tp = tv + 4 + idx * 4
    t = tp + u32(tp)
    tvt = t - i32(t)
    
    type_f = field(tvt, t, 1)
    raw_type = data[type_f] if type_f else 0
    
    if raw_type == 9:  # INT8
        name_f = field(tvt, t, 3)
        name = "?"
        if name_f:
            ns = name_f + u32(name_f)
            nl = u32(ns)
            name = data[ns+4:ns+4+nl].decode('utf-8', errors='ignore')
        
        quant_f = field(tvt, t, 4)
        scale = "N/A"
        zp = "N/A"
        if quant_f:
            q = quant_f + u32(quant_f)
            qvt = q - i32(q)
            sc_f = field(qvt, q, 2)
            zp_f = field(qvt, q, 3)
            if sc_f:
                scv = sc_f + u32(sc_f)
                nsc = u32(scv)
                scale = f32(scv + 4)
            if zp_f:
                zpv = zp_f + u32(zp_f)
                zp = i64(zpv + 4)
        
        print(f"  [{idx}] {name}: scale={scale}, zero_point={zp}")
        count += 1

# Conclusion
print()
print("=" * 60)
print("DIAGNOSIS")
print("=" * 60)

# Check input/output types
for idx in iids:
    tp = tv + 4 + idx * 4
    t = tp + u32(tp)
    tvt = t - i32(t)
    type_f = field(tvt, t, 1)
    raw_type = data[type_f] if type_f else 0
    type_name = type_names.get(raw_type, f"UNKNOWN({raw_type})")
    print(f"  Input tensor type:  {type_name}")

for idx in oids:
    tp = tv + 4 + idx * 4
    t = tp + u32(tp)
    tvt = t - i32(t)
    type_f = field(tvt, t, 1)
    raw_type = data[type_f] if type_f else 0
    type_name = type_names.get(raw_type, f"UNKNOWN({raw_type})")
    print(f"  Output tensor type: {type_name}")

print()
print("  KEY FINDING:")
print("  Your model 'best_int8.tflite' likely has FLOAT32 input/output tensors")
print("  with INT8-quantized internal layers (dynamic range quantization).")
print("  This means:")
print("    - Input: expects FLOAT32 values in [0, 1] range (pixel/255.0)")
print("    - Output: produces FLOAT32 values (no dequantization needed)")
print("    - The Kotlin code's INT8 quantization logic should NOT be triggered")
print()
print("  Your Kotlin code correctly handles this IF the TFLite runtime reports")
print("  inputDataType as FLOAT32. Check your Logcat for the actual detected types.")
