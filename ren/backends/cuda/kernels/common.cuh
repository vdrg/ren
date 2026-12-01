#pragma once

#ifndef __CUDACC_RTC__
#include <cassert>
#endif

#include "montgomery.cuh"

// Shared modular arithmetic helpers for RNS-aware CUDA kernels.
// Layout convention: [prime][coeff] = [p0[0..n-1], p1[0..n-1], ...]

/**
 * @returns the bit width of `p`
 */
__device__ __host__ __forceinline__ unsigned int
ren_bit_width_u64(unsigned long long p) {
  if (p == 0)
    return 0;
#if defined(__CUDA_ARCH__)
  return 64U - (unsigned int)__clzll(p);
#else
  return 64U - (unsigned int)__builtin_clzll(p);
#endif
}

enum class RenResidueMode {
  Balanced,
  Nonnegative,
};

// Basic same-modulus arithmetic on already-reduced residues.
template <typename T>
__device__ __host__ __forceinline__ T ren_mod_add(T a, T b, T p) {
  T s = a + b;
  return (s >= p) ? (s - p) : s;
}

template <typename T>
__device__ __host__ __forceinline__ T ren_mod_sub(T a, T b, T p) {
  return (a >= b) ? (a - b) : (a + p - b);
}

template <typename T>
__device__ __host__ __forceinline__ T ren_mod_neg(T a, T p) {
  return (a == 0) ? 0 : (p - a);
}

// Reduce a in [0, factor*p) to [0, p). factor >= 1, p > 0, and factor*p
// must fit in T.
template <typename T>
__device__ __host__ __forceinline__ T ren_mod_reduce(T a, T p,
                                                     unsigned int factor = 2) {
#if DEBUG >= 1
  using Wide = typename RenWord<T>::wide_t;
  const Wide bound = (Wide)p * factor;
  assert(factor > 0 && p > 0 && bound < ((Wide)1 << RenWord<T>::bits) &&
         (Wide)a < bound);
#endif
  while (factor > 1) {
    factor -= factor / 2; // Halve the bound, rounding up.
    const T multiple = p * factor;
    a = a >= multiple ? a - multiple : a;
  }
  return a;
}

template <typename T>
__device__ __host__ __forceinline__ T ren_reduce(unsigned long long a, T p) {
  const unsigned long long p_wide = (unsigned long long)p;
  while (a >= p_wide)
    a -= p_wide;
  return (T)a;
}

// Montgomery multiply: a*b must be below p*R, with p < R/2. A word-sized
// operand and a canonical operand satisfy this bound. The lazy result is in
// [0, 2p). The caller chooses operand/table forms to preserve the intended domain.
template <typename T>
__device__ __host__ __forceinline__ T ren_mont_mul_lazy(T a, T b, T p,
                                                        T p_inv) {
  using Wide = typename RenWord<T>::wide_t;
  Wide z = (Wide)a * (Wide)b;
  T t = (T)z * p_inv;
  Wide u = (Wide)t * (Wide)p;
  T r = (T)((z + u) >> RenWord<T>::bits);
#if DEBUG >= 1
  assert(r < p + p);
#endif
  return r;
}

// Canonical Montgomery result in [0, p), sharing the lazy multiply body.
template <typename T>
__device__ __host__ __forceinline__ T ren_mont_mul(T a, T b, T p, T p_inv) {
  return ren_mod_reduce(ren_mont_mul_lazy(a, b, p, p_inv), p);
}

// Split the sum of one radix digit from each t_i/p_i into whole and fractional
// parts. The unprocessed tails add strictly less than Count last-place units.
template <typename T, unsigned int Count> struct RenCrtColumn {
  T fraction;
  unsigned int whole = 0;

  __device__ __host__ __forceinline__ void add(T digit) {
    fraction += digit;
    whole += fraction < digit;
  }

  __device__ __host__ __forceinline__ bool may_carry() const {
    return fraction > T(0) - T(Count);
  }
};

// Decide whether the trailing fractions sum to at least needed. Their odd,
// coprime denominators preclude equality at a positive integer.
template <typename T, unsigned int Count>
__device__ __host__ __noinline__ bool
ren_crt_carry(const T (&remainders)[Count], const T *primes, const T *p_inv,
              const T *r2, T needed) {
  T rem[Count];
  for (unsigned int i = 0; i < Count; ++i)
    rem[i] = remainders[i];
  for (;;) {
    RenCrtColumn<T, Count> col{};
    for (unsigned int i = 0; i < Count; ++i) {
      rem[i] = ren_mont_mul(rem[i], r2[i], primes[i], p_inv[i]);
      col.add(rem[i] * p_inv[i]);
    }
    if (col.whole >= needed)
      return true;
    if (col.whole + 1 < needed || !col.may_carry())
      return false;
    needed = T(0) - col.fraction;
  }
}

// Decode the Montgomery partials in place. Return sum_i t_i/p_i rounded
// to the nearest integer for balanced residues or down for nonnegative residues.
// For radix R and r = R*t mod p, digit*p + r = R*t. Thus the low word
// of r*(-1/p) is the first radix digit of t/p, and r is its remainder.
template <RenResidueMode Mode, typename T, unsigned int Count>
__device__ __host__ __forceinline__ unsigned int
ren_decode_crt_partials(T (&partials)[Count], const T *primes, const T *p_inv,
                        const T *r2) {
  constexpr T bias =
      Mode == RenResidueMode::Balanced ? T(1) << (RenWord<T>::bits - 1) : 0;
  RenCrtColumn<T, Count> col{bias};
  for (unsigned int i = 0; i < Count; ++i)
    col.add(partials[i] * p_inv[i]);
  const bool carry = col.may_carry() && ren_crt_carry(partials, primes, p_inv,
                                                      r2, T(0) - col.fraction);
  for (unsigned int i = 0; i < Count; ++i)
    partials[i] = ren_mont_mul_lazy(partials[i], T(1), primes[i], p_inv[i]);
  return col.whole + carry;
}

template <typename T, unsigned long long NUM_PARTIALS>
__device__ __forceinline__ T ren_mont_dot(const T (&partials)[NUM_PARTIALS],
                                          T q, T pinv_q, const T *weights,
                                          typename RenWord<T>::wide_t z) {
  using Wide = typename RenWord<T>::wide_t;
  constexpr unsigned int bits = RenWord<T>::bits;
  // Starting at z < q*R, subtract q*R as needed to finish with one Montgomery reduction.
  for (unsigned long long src_idx = 0; src_idx < NUM_PARTIALS; ++src_idx) {
    z += (Wide)partials[src_idx] * (Wide)__ldg(&weights[src_idx]);
    if ((T)(z >> bits) >= q)
      z -= (Wide)q << bits;
  }
  const T t = (T)z * pinv_q;
  return ren_mod_reduce((T)((z + (Wide)t * (Wide)q) >> bits), q);
}

template <typename T, unsigned long long NUM_PARTIALS>
__device__ __forceinline__ T ren_lift_partials_exact(
    const T (&partials)[NUM_PARTIALS], unsigned int correction, T q, T pinv_q,
    const T *mi_r2_scaled_row, T prod_r2_scaled) {
  const T acc = ren_mont_dot(partials, q, pinv_q, mi_r2_scaled_row, 0);
  const T correction_mod =
      ren_mont_mul(prod_r2_scaled, (T)correction, q, pinv_q);
  return ren_mod_sub(acc, correction_mod, q);
}
