// © 2026 - Código de referencia para TX Engine
//
// Características:
//  - Pose: N huesos, cada hueso tiene rotación (quat) y translation (vec3) opcional
//  - Keyframe selection por error L2 sobre transformaciones (umbral configurable)
//  - Delta encoding: se guarda la diferencia respecto al keyframe anterior en el track
//  - Quantization: compresión a 16 bits por componente (int16_t) con rango adaptable
//  - Buffer binario simple (vector<uint8_t>), con layout documentado en comentarios
//
// Notas:
//  - Esto es una referencia demostrativa; para producción aplica entropía, packaging,
//    checksums, versioning, y/o bridge a decodificador en GPU/SPU si es necesario.
//  - La cuantización actual mapea floats dentro de un rango [min,max] a int16_t. 
//    Asegúrate de ajustar rangos según tus datos para máxima eficiencia.
//
// Compilar:
//   g++ -std=c++17 CMC.cpp -O3 -march=native -o cmc_test
//
// Ejecución:
//   ./cmc_test

#include <bits/stdc++.h>
using namespace std;

/* -------------------------
   Tipos básicos y utilidades
   ------------------------- */

struct Vec3 {
    float x, y, z;
    Vec3(): x(0), y(0), z(0) {}
    Vec3(float X, float Y, float Z): x(X), y(Y), z(Z) {}
    Vec3 operator-(const Vec3& o) const { return Vec3(x-o.x, y-o.y, z-o.z); }
    Vec3 operator+(const Vec3& o) const { return Vec3(x+o.x, y+o.y, z+o.z); }
};

struct Quat {
    float x, y, z, w; // normalized quaternion assumed
    Quat(): x(0), y(0), z(0), w(1) {}
    Quat(float X, float Y, float Z, float W): x(X), y(Y), z(Z), w(W) {}
    // simple difference metric (not angular error exact) for demo
};

inline double sqr(double v){ return v*v; }

/* compute simple L2 distance between two quaternions interpreted as 4D vectors.
   For production, use proper angular distance: angle = 2*acos(|dot(q1,q2)|)
*/
double quat_distance_l2(const Quat& a, const Quat& b) {
    return sqrt(sqr((double)a.x-(double)b.x)+sqr((double)a.y-(double)b.y)+sqr((double)a.z-(double)b.z)+sqr((double)a.w-(double)b.w));
}

double vec3_distance_l2(const Vec3& a, const Vec3& b) {
    return sqrt(sqr((double)a.x-(double)b.x)+sqr((double)a.y-(double)b.y)+sqr((double)a.z-(double)b.z));
}

/* -------------------------
   Pose / Animation container
   ------------------------- */

struct Pose {
    // bones size = N
    vector<Quat> rotations; // per-bone quaternion
    vector<Vec3> translations; // optional (same length as rotations)
    Pose() {}
    Pose(size_t bones) {
        rotations.resize(bones);
        translations.resize(bones);
    }
    size_t boneCount() const { return rotations.size(); }
};

struct Animation {
    vector<Pose> frames;
    float frameRate = 30.0f;
    size_t boneCount() const { 
        return frames.empty()?0:frames[0].boneCount();
    }
    size_t frameCount() const { return frames.size(); }
};

/* -------------------------
   Compressed format (simple)
   -------------------------

Layout (bytes):
[ header ]
- uint32_t magic = 0xCMC0A (4)
- uint16_t version (2)
- uint16_t boneCount (2)
- uint32_t frameCount (4)
- float frameRate (4)
- uint8_t quantMode (1) // 0 = per-track range, 1 = global range
- reserved/padding (5)

[ tracks metadata ]
for each bone:
  - uint32_t keyframeCount
  - for each keyframe: uint32_t frameIndex
  - uint8_t flags (bit0: hasTranslation)

[ payload ]
for each bone:
  - optional per-track range (min/max) if quantMode==0: (minRotX,minRotY,minRotZ,minRotW,maxRotX,... 8*4 floats)
  - for each keyframe:
      - quantized rotation delta: 4 * int16_t (8 bytes)
      - if hasTranslation: 3 * int16_t (6 bytes)
(we store deltas relative to previous keyframe; first keyframe is absolute from identity)
*/

struct CompressedTrack {
    // metadata and packed payload stored in a contiguous buffer
    vector<uint32_t> keyFrameIndices;
    vector<uint8_t> payload; // binary payload for this track
    // (In production we would have offsets, lengths and better layout)
};

struct CompressedAnimation {
    uint16_t version = 1;
    uint16_t boneCount = 0;
    uint32_t frameCount = 0;
    float frameRate = 30.0f;
    uint8_t quantMode = 0;
    vector<CompressedTrack> tracks;
    vector<uint8_t> headerBlob; // for simple serialization convenience
};

/* -------------------------
   Quantization helpers
   ------------------------- */

struct Range4 {
    float minv[4];
    float maxv[4];
};

struct Range3 {
    float minv[3];
    float maxv[3];
};

// map float in [min,max] to int16_t in [-32767,32767]
inline int16_t float_to_i16(float v, float mn, float mx) {
    if (v < mn) v = mn;
    if (v > mx) v = mx;
    // scale
    if (mx - mn <= 1e-9f) return 0;
    double t = (double)(v - mn) / (double)(mx - mn);
    int32_t q = (int32_t)round( (t * 2.0 * 32767.0) - 32767.0 );
    if (q < -32767) q = -32767;
    if (q > 32767) q = 32767;
    return (int16_t)q;
}

inline float i16_to_float(int16_t q, float mn, float mx) {
    double t = ((double)q + 32767.0) / (2.0 * 32767.0);
    return (float)(mn + t * (mx - mn));
}

/* -------------------------
   CMC Encoder / Decoder
   ------------------------- */

struct CMCConfig {
    double keyframeErrorThreshold = 0.01; // L2 error threshold for per-bone choose keyframe (tune)
    bool includeTranslations = true;
    bool perTrackRange = true; // quantMode: per-track range if true, else global range
};

class CMCEncoder {
public:
    CMCEncoder(const CMCConfig& cfg = CMCConfig()): config(cfg) {}

    // Encode an animation into CompressedAnimation
    CompressedAnimation encode(const Animation& anim) {
        CompressedAnimation out;
        out.version = 1;
        out.boneCount = (uint16_t)anim.boneCount();
        out.frameCount = (uint32_t)anim.frameCount();
        out.frameRate = anim.frameRate;
        out.quantMode = config.perTrackRange ? 0 : 1;
        out.tracks.resize(out.boneCount);

        if (anim.frameCount == 0 || anim.boneCount() == 0) return out;

        size_t bones = anim.boneCount();
        size_t frames = anim.frameCount();

        // For global ranges, scan min/max
        Range4 globalRotRange;
        Range3 globalTransRange;
        init_ranges(globalRotRange, globalTransRange);
        if (!config.perTrackRange) {
            compute_global_ranges(anim, globalRotRange, globalTransRange);
        }

        // For each bone, select keyframes by thresholding delta vs last keyframe
        for (size_t b = 0; b < bones; ++b) {
            CompressedTrack& track = out.tracks[b];
            // First pass: decide keyframes
            vector<uint32_t>& keys = track.keyFrameIndices;
            keys.clear();
            keys.push_back(0); // always first frame as keyframe

            for (size_t f = 1; f < frames; ++f) {
                // compute error between frame f and last keyframe
                size_t last = keys.back();
                double errRot = quat_distance_l2(anim.frames[f].rotations[b], anim.frames[last].rotations[b]);
                double errTrans = 0.0;
                if (config.includeTranslations) {
                    errTrans = vec3_distance_l2(anim.frames[f].translations[b], anim.frames[last].translations[b]);
                }
                double err = errRot + errTrans;
                if (err > config.keyframeErrorThreshold) {
                    keys.push_back((uint32_t)f);
                }
            }
            // Always include last frame for safety
            if (keys.empty() || keys.back() != frames-1) keys.push_back((uint32_t)frames-1);

            // Prepare per-track range if requested
            Range4 rRot;
            Range3 rTrans;
            if (config.perTrackRange) {
                compute_track_ranges(anim, b, rRot, rTrans);
            } else {
                rRot = globalRotRange;
                rTrans = globalTransRange;
            }

            // Serialize ranges then payload
            // We'll store range first (8 floats) in payload (little-endian)
            track.payload.clear();
            append_f32(track.payload, rRot.minv[0]);
            append_f32(track.payload, rRot.minv[1]);
            append_f32(track.payload, rRot.minv[2]);
            append_f32(track.payload, rRot.minv[3]);
            append_f32(track.payload, rRot.maxv[0]);
            append_f32(track.payload, rRot.maxv[1]);
            append_f32(track.payload, rRot.maxv[2]);
            append_f32(track.payload, rRot.maxv[3]);
            append_f32(track.payload, rTrans.minv[0]);
            append_f32(track.payload, rTrans.minv[1]);
            append_f32(track.payload, rTrans.minv[2]);
            append_f32(track.payload, rTrans.maxv[0]);
            append_f32(track.payload, rTrans.maxv[1]);
            append_f32(track.payload, rTrans.maxv[2]);

            // For each keyframe, store quantized rotation (4*int16) and optional translation (3*int16)
            uint32_t prevFrameIdx = 0;
            Quat prevQuat = anim.frames[0].rotations[b];
            Vec3 prevTrans = anim.frames[0].translations[b];

            for (size_t ki = 0; ki < keys.size(); ++ki) {
                uint32_t fi = keys[ki];
                // compute delta = current - prev (component-wise)
                const Quat& curQ = anim.frames[fi].rotations[b];
                const Vec3& curT = anim.frames[fi].translations[b];

                float dq[4];
                dq[0] = curQ.x - prevQuat.x;
                dq[1] = curQ.y - prevQuat.y;
                dq[2] = curQ.z - prevQuat.z;
                dq[3] = curQ.w - prevQuat.w;

                int16_t qrot[4];
                for (int k=0;k<4;++k) qrot[k] = float_to_i16(dq[k], rRot.minv[k], rRot.maxv[k]);
                append_i16_array(track.payload, qrot, 4);

                if (config.includeTranslations) {
                    float dt[3];
                    dt[0] = curT.x - prevTrans.x;
                    dt[1] = curT.y - prevTrans.y;
                    dt[2] = curT.z - prevTrans.z;
                    int16_t qtr[3];
                    for (int k=0;k<3;++k) qtr[k] = float_to_i16(dt[k], rTrans.minv[k], rTrans.maxv[k]);
                    append_i16_array(track.payload, qtr, 3);
                }

                prevQuat = curQ;
                prevTrans = curT;
                prevFrameIdx = fi;
            }
        }

        // Simple header blob (not used for full serialization here)
        out.headerBlob.clear();
        // Could fill with magic/version etc.

        return out;
    }

private:
    CMCConfig config;

    void init_ranges(Range4& rRot, Range3& rTrans) {
        for (int i=0;i<4;++i) rRot.minv[i] =  1e9f, rRot.maxv[i] = -1e9f;
        for (int i=0;i<3;++i) rTrans.minv[i] = 1e9f, rTrans.maxv[i] = -1e9f;
    }

    void compute_global_ranges(const Animation& anim, Range4& rRot, Range3& rTrans) {
        init_ranges(rRot, rTrans);
        for (const Pose& p : anim.frames) {
            size_t bcount = p.boneCount();
            for (size_t b=0;b<bcount;++b) {
                const Quat& q = p.rotations[b];
                rRot.minv[0] = min(rRot.minv[0], q.x);
                rRot.minv[1] = min(rRot.minv[1], q.y);
                rRot.minv[2] = min(rRot.minv[2], q.z);
                rRot.minv[3] = min(rRot.minv[3], q.w);
                rRot.maxv[0] = max(rRot.maxv[0], q.x);
                rRot.maxv[1] = max(rRot.maxv[1], q.y);
                rRot.maxv[2] = max(rRot.maxv[2], q.z);
                rRot.maxv[3] = max(rRot.maxv[3], q.w);

                if (config.includeTranslations) {
                    const Vec3& t = p.translations[b];
                    rTrans.minv[0] = min(rTrans.minv[0], t.x);
                    rTrans.minv[1] = min(rTrans.minv[1], t.y);
                    rTrans.minv[2] = min(rTrans.minv[2], t.z);
                    rTrans.maxv[0] = max(rTrans.maxv[0], t.x);
                    rTrans.maxv[1] = max(rTrans.maxv[1], t.y);
                    rTrans.maxv[2] = max(rTrans.maxv[2], t.z);
                }
            }
        }
        // Small guard if no variance
        for (int i=0;i<4;++i) if (rRot.maxv[i] - rRot.minv[i] < 1e-6f) { rRot.maxv[i] = rRot.minv[i] + 1e-3f; }
        for (int i=0;i<3;++i) if (rTrans.maxv[i] - rTrans.minv[i] < 1e-6f) { rTrans.maxv[i] = rTrans.minv[i] + 1e-3f; }
    }

    void compute_track_ranges(const Animation& anim, size_t boneIdx, Range4& rRot, Range3& rTrans) {
        for (int i=0;i<4;++i) rRot.minv[i] =  1e9f, rRot.maxv[i] = -1e9f;
        for (int i=0;i<3;++i) rTrans.minv[i] = 1e9f, rTrans.maxv[i] = -1e9f;
        for (const Pose& p : anim.frames) {
            const Quat& q = p.rotations[boneIdx];
            rRot.minv[0] = min(rRot.minv[0], q.x);
            rRot.minv[1] = min(rRot.minv[1], q.y);
            rRot.minv[2] = min(rRot.minv[2], q.z);
            rRot.minv[3] = min(rRot.minv[3], q.w);
            rRot.maxv[0] = max(rRot.maxv[0], q.x);
            rRot.maxv[1] = max(rRot.maxv[1], q.y);
            rRot.maxv[2] = max(rRot.maxv[2], q.z);
            rRot.maxv[3] = max(rRot.maxv[3], q.w);
            if (config.includeTranslations) {
                const Vec3& t = p.translations[boneIdx];
                rTrans.minv[0] = min(rTrans.minv[0], t.x);
                rTrans.minv[1] = min(rTrans.minv[1], t.y);
                rTrans.minv[2] = min(rTrans.minv[2], t.z);
                rTrans.maxv[0] = max(rTrans.maxv[0], t.x);
                rTrans.maxv[1] = max(rTrans.maxv[1], t.y);
                rTrans.maxv[2] = max(rTrans.maxv[2], t.z);
            }
        }
        for (int i=0;i<4;++i) if (rRot.maxv[i] - rRot.minv[i] < 1e-6f) { rRot.maxv[i] = rRot.minv[i] + 1e-3f; }
        for (int i=0;i<3;++i) if (rTrans.maxv[i] - rTrans.minv[i] < 1e-6f) { rTrans.maxv[i] = rTrans.minv[i] + 1e-3f; }
    }

    // append helpers
    void append_f32(vector<uint8_t>& buf, float v) {
        uint8_t tmp[4];
        memcpy(tmp, &v, 4);
        buf.insert(buf.end(), tmp, tmp+4);
    }
    void append_i16_array(vector<uint8_t>& buf, const int16_t* arr, size_t n) {
        for (size_t i=0;i<n;++i) {
            int16_t v = arr[i];
            uint8_t tmp[2];
            memcpy(tmp, &v, 2);
            buf.push_back(tmp[0]);
            buf.push_back(tmp[1]);
        }
    }
};

/* -------------------------
   Decoder (reconstruct)
   ------------------------- */

class CMCDecoder {
public:
    CMCDecoder() {}

    // Reconstruct animation as full frames (no interpolation) - fills frames at key indices
    Animation decode(const CompressedAnimation& comp) {
        Animation out;
        out.frameRate = comp.frameRate;
        out.frames.resize(comp.frameCount);
        size_t bones = comp.boneCount;
        size_t frames = comp.frameCount;
        for (size_t f=0; f<frames; ++f) {
            out.frames[f] = Pose(bones);
        }

        for (size_t b=0; b<bones; ++b) {
            const CompressedTrack& t = comp.tracks[b];
            // read payload sequentially
            size_t ptr = 0;
            const vector<uint8_t>& pb = t.payload;
            // read ranges
            Range4 rRot;
            rRot.minv[0] = read_f32(pb, ptr); ptr += 4;
            rRot.minv[1] = read_f32(pb, ptr); ptr += 4;
            rRot.minv[2] = read_f32(pb, ptr); ptr += 4;
            rRot.minv[3] = read_f32(pb, ptr); ptr += 4;
            rRot.maxv[0] = read_f32(pb, ptr); ptr += 4;
            rRot.maxv[1] = read_f32(pb, ptr); ptr += 4;
            rRot.maxv[2] = read_f32(pb, ptr); ptr += 4;
            rRot.maxv[3] = read_f32(pb, ptr); ptr += 4;
            Range3 rTrans;
            rTrans.minv[0] = read_f32(pb, ptr); ptr += 4;
            rTrans.minv[1] = read_f32(pb, ptr); ptr += 4;
            rTrans.minv[2] = read_f32(pb, ptr); ptr += 4;
            rTrans.maxv[0] = read_f32(pb, ptr); ptr += 4;
            rTrans.maxv[1] = read_f32(pb, ptr); ptr += 4;
            rTrans.maxv[2] = read_f32(pb, ptr); ptr += 4;

            // Now read keyframes payload. In this simplified codec we assume keys correspond to
            // track.keyFrameIndices.size() items, and in the same order payloads were appended.
            uint32_t keyCount = (uint32_t)t.keyFrameIndices.size();
            uint32_t prevFrameIdx = 0;
            Quat prevQuat; prevQuat.x = prevQuat.y = prevQuat.z = 0.0f; prevQuat.w = 1.0f;
            Vec3 prevTrans; prevTrans.x = prevTrans.y = prevTrans.z = 0.0f;

            for (uint32_t ki = 0; ki < keyCount; ++ki) {
                // read 4*int16
                int16_t qrot[4];
                for (int k=0;k<4;++k) {
                    qrot[k] = read_i16(pb, ptr); ptr += 2;
                }
                float dq[4];
                for (int k=0;k<4;++k) dq[k] = i16_to_float(qrot[k], rRot.minv[k], rRot.maxv[k]);

                Quat curQ;
                curQ.x = prevQuat.x + dq[0];
                curQ.y = prevQuat.y + dq[1];
                curQ.z = prevQuat.z + dq[2];
                curQ.w = prevQuat.w + dq[3];

                Vec3 curT;
                if (!t.keyFrameIndices.empty()) {
                    // if has translation, read 3*int16
                    int16_t qtr[3];
                    qtr[0] = read_i16(pb, ptr); ptr += 2;
                    qtr[1] = read_i16(pb, ptr); ptr += 2;
                    qtr[2] = read_i16(pb, ptr); ptr += 2;
                    float dt[3];
                    dt[0] = i16_to_float(qtr[0], rTrans.minv[0], rTrans.maxv[0]);
                    dt[1] = i16_to_float(qtr[1], rTrans.minv[1], rTrans.maxv[1]);
                    dt[2] = i16_to_float(qtr[2], rTrans.minv[2], rTrans.maxv[2]);
                    curT.x = prevTrans.x + dt[0];
                    curT.y = prevTrans.y + dt[1];
                    curT.z = prevTrans.z + dt[2];
                } else {
                    curT = prevTrans;
                }

                uint32_t frameIdx = t.keyFrameIndices[ki];
                out.frames[frameIdx].rotations[b] = curQ;
                out.frames[frameIdx].translations[b] = curT;

                prevQuat = curQ;
                prevTrans = curT;
                prevFrameIdx = frameIdx;
            }

            // NOTE: For intermediate frames (between keyframes) decoder leaves them as default
            // In production you'd interpolate or apply motion reconstruction (e.g., linear/slerp or NN)
        }

        return out;
    }

private:
    static float read_f32(const vector<uint8_t>& buf, size_t offset) {
        float v=0.0f;
        memcpy(&v, buf.data()+offset, 4);
        return v;
    }
    static int16_t read_i16(const vector<uint8_t>& buf, size_t offset) {
        int16_t v=0;
        memcpy(&v, buf.data()+offset, 2);
        return v;
    }
};

/* -------------------------
   Utilities: RMSE / tests
   ------------------------- */

double compute_rmse(const Animation& a, const Animation& b) {
    // compare only frames that exist in both and bones count equal
    if (a.frameCount() != b.frameCount() || a.boneCount() != b.boneCount()) return 1e9;
    double sum = 0.0;
    size_t N = 0;
    for (size_t f=0; f<a.frameCount(); ++f) {
        for (size_t b=0; b<a.boneCount(); ++b) {
            double dr = quat_distance_l2(a.frames[f].rotations[b], b < b ? b : b); // placeholder to avoid unused
            // We'll compute rotation L2 and translation L2
            double rotErr = quat_distance_l2(a.frames[f].rotations[b], b < b ? b : b); // we'll replace
            // Oops - fix: compute correctly
        }
    }
    // Implement correctly: iterate and compute per-component squared errors
    sum = 0.0;
    N = 0;
    for (size_t f=0; f<a.frameCount(); ++f) {
        for (size_t i=0; i<a.boneCount(); ++i) {
            const Quat& qa = a.frames[f].rotations[i];
            const Quat& qb = b.frames[f].rotations[i];
            sum += sqr( (double)qa.x - (double)qb.x );
            sum += sqr( (double)qa.y - (double)qb.y );
            sum += sqr( (double)qa.z - (double)qb.z );
            sum += sqr( (double)qa.w - (double)qb.w );
            N += 4;
            const Vec3& ta = a.frames[f].translations[i];
            const Vec3& tb = b.frames[f].translations[i];
            sum += sqr( (double)ta.x - (double)tb.x );
            sum += sqr( (double)ta.y - (double)tb.y );
            sum += sqr( (double)ta.z - (double)tb.z );
            N += 3;
        }
    }
    if (N==0) return 0.0;
    return sqrt(sum / (double)N);
}

/* -------------------------
   Demo: synthetic animation generator + encode/decode
   ------------------------- */

Animation generate_synthetic_animation(size_t frames, size_t bones) {
    Animation anim;
    anim.frameRate = 30.0f;
    anim.frames.resize(frames);
    for (size_t f=0; f<frames; ++f) {
        anim.frames[f] = Pose(bones);
        float t = (float)f / 30.0f;
        for (size_t b=0; b<bones; ++b) {
            // simple oscillation: rotation components oscillate with different frequencies
            float fx = sinf(t * (1.0f + 0.3f * (float)b)) * 0.1f; // small rotation delta
            float fy = cosf(t * (1.2f + 0.2f*(float)b)) * 0.08f;
            float fz = sinf(t * (0.8f + 0.25f*(float)b)) * 0.06f;
            float fw = sqrtf(1.0f - fx*fx - fy*fy - fz*fz);
            anim.frames[f].rotations[b] = Quat(fx, fy, fz, fw);
            // translations: slow movement
            anim.frames[f].translations[b] = Vec3( sinf(t*(0.4f+b*0.05f))*0.5f, cosf(t*(0.3f+b*0.04f))*0.3f, sinf(t*(0.25f+b*0.03f))*0.2f );
        }
    }
    return anim;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    cout << "CMC demo: Compressed Motion Codec (reference)\n";

    size_t frames = 120; // 4 seconds at 30fps
    size_t bones = 24;

    cout << "Generating synthetic animation: frames=" << frames << " bones=" << bones << "\n";
    Animation anim = generate_synthetic_animation(frames, bones);

    CMCConfig cfg;
    cfg.keyframeErrorThreshold = 0.02; // tune for more/fewer keyframes
    cfg.includeTranslations = true;
    cfg.perTrackRange = true;

    CMCEncoder encoder(cfg);
    cout << "Encoding animation...\n";
    CompressedAnimation comp = encoder.encode(anim);

    // estimate compressed size
    size_t totalPayload = 0;
    for (const CompressedTrack& t : comp.tracks) totalPayload += t.payload.size();
    cout << "Compressed approx payload bytes: " << totalPayload << "\n";

    CMCDecoder decoder;
    cout << "Decoding animation (reconstruct keyframes only)...\n";
    Animation out = decoder.decode(comp);

    // Note: decoder fills only keyframes. For a fair RMSE, we will compare only keyframes present
    // Build full reconstructed frames by simple nearest-keyframe fill (fast fallback)
    // Create a copy 'recon' where non-key frames get previous keyframe transform
    Animation recon = out;
    recon.frameRate = anim.frameRate;
    recon.frames.resize(anim.frameCount);
    // initialize with identity
    for (size_t f=0; f<anim.frameCount(); ++f) recon.frames[f] = Pose(bones);

    for (size_t b=0; b<bones; ++b) {
        const CompressedTrack& t = comp.tracks[b];
        if (t.keyFrameIndices.empty()) {
            // no keys? skip
            for (size_t f=0; f<frames; ++f) {
                recon.frames[f].rotations[b] = Quat(0,0,0,1);
                recon.frames[f].translations[b] = Vec3(0,0,0);
            }
            continue;
        }
        // for each key, set that frame; fill forward until next key
        for (size_t ki=0; ki<t.keyFrameIndices.size(); ++ki) {
            uint32_t fidx = t.keyFrameIndices[ki];
            // take reconstructed out.frames[fidx]
            recon.frames[fidx].rotations[b] = out.frames[fidx].rotations[b];
            recon.frames[fidx].translations[b] = out.frames[fidx].translations[b];
            // fill forward
            uint32_t next = (ki+1 < t.keyFrameIndices.size()) ? t.keyFrameIndices[ki+1] : (uint32_t)(frames-1);
            for (uint32_t ff = fidx; ff <= next; ++ff) {
                recon.frames[ff].rotations[b] = recon.frames[fidx].rotations[b];
                recon.frames[ff].translations[b] = recon.frames[fidx].translations[b];
            }
        }
    }

    double rmse = compute_rmse(anim, recon);
    cout << fixed << setprecision(6);
    cout << "Reconstructed RMSE (rotation+translation components) = " << rmse << "\n";
    cout << "Original uncompressed size (approx float32) = " << (anim.frameCount()*bones*(4+3)*4) << " bytes\n";
    cout << "Compressed payload bytes = " << totalPayload << "\n";
    double ratio = (double)(anim.frameCount()*bones*(4+3)*4) / (double)max<size_t>(1,totalPayload);
    cout << "Compression ratio (raw floats / payload) ~ " << ratio << "x\n";

    cout << "\nKeyframe counts per bone (sample):\n";
    for (size_t b=0; b<min<size_t>(bones,8); ++b) {
        cout << " bone " << b << " keys=" << comp.tracks[b].keyFrameIndices.size() << "\n";
    }

    cout << "\nDemo finished.\n";
    return 0;

}
