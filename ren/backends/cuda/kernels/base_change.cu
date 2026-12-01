#include "common.cuh"

// Per-coefficient base change: each thread loads all source limbs for one
// coefficient, computes every destination limb for that coefficient, then
// writes them back. That keeps the source coefficient hot in registers instead
// of re-reading the same source limbs once per destination prime.
//
// NumSrc and NumDst are template-provided compile-time basis sizes for this
// kernel instance, and Mode selects the residue convention at compile time.
/**
 * @brief Performs coefficient-domain ring transport between RNS bases.
 *
 * Storage stays canonical Montgomery at the boundaries:
 * - src[i * n + j] is coefficient j modulo primes_src[i], in Montgomery form
 * - dst[i * n + j] is coefficient j modulo primes_dst[i], also in Montgomery form
 *
 * Let m be the product of the source primes and m_i = m / p_i. For each
 * source residue a_i, the CRT partial is t_i = a_i * m_i^{-1} mod p_i.
 * The correction is round(sum_i t_i/p_i) for balanced residues and
 * floor(sum_i t_i/p_i) for nonnegative residues.
 *
 * Each normal-form partial fits in T. Multiplication by a canonical table
 * weight satisfies the Montgomery reduction bound without first reducing the
 * partial modulo the destination prime. The R^2 factor in the weights leaves
 * the result in Montgomery form after reduction.
 *
 * @param src source polynomial in coefficient domain.
 * @param dst destination polynomial in coefficient domain.
 * @param n number of coefficients in the polynomial.
 * @param primes_src source primes.
 * @param primes_dst destination primes.
 * @param p_inv_src Montgomery reduction constants for the source primes.
 * @param p_inv_dst Montgomery reduction constants for the destination primes.
 * @param r2_src squared Montgomery radix modulo each source prime.
 * @param dst_src_indices source-basis index for each destination prime, or
 *                        UINT32_MAX when that destination prime is newly added.
 * @param inv_src_mont m_i^{-1} mod p_i in Montgomery form.
 * @param mi_r2_scaled (m_i mod q_d) * R^2 mod q_d, laid out as [dst_idx][src_idx].
 * @param prod_r2_scaled (m mod q_d) * R^2 mod q_d for the residue correction term.
 */
template <typename T, unsigned long long NumSrc, unsigned long long NumDst,
          RenResidueMode Mode>
__global__ void ren_base_change_coeff(
    const T *__restrict__ src, T *__restrict__ dst, unsigned long long n,
    const T *__restrict__ primes_src, const T *__restrict__ primes_dst,
    const T *__restrict__ p_inv_src, const T *__restrict__ p_inv_dst,
    const T *__restrict__ r2_src,
    const unsigned int *__restrict__ dst_src_indices,
    const T *__restrict__ inv_src_mont, const T *__restrict__ mi_r2_scaled,
    const T *__restrict__ prod_r2_scaled) {
  static_assert(NumSrc > 0, "NumSrc must be positive");
  static_assert(NumDst > 0, "NumDst must be positive");

  unsigned long long coeff_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (coeff_idx >= n)
    return;

  T partials[NumSrc];

  for (unsigned long long src_idx = 0; src_idx < NumSrc; ++src_idx) {
    const T p_src = __ldg(&primes_src[src_idx]);
    const T pinv_src = __ldg(&p_inv_src[src_idx]);
    const T a_i = __ldg(&src[src_idx * n + coeff_idx]);

#if DEBUG >= 1
    assert((unsigned long long)a_i < (unsigned long long)p_src);
#endif

    partials[src_idx] =
        ren_mont_mul(a_i, __ldg(&inv_src_mont[src_idx]), p_src, pinv_src);
  }

  const unsigned int correction =
      ren_decode_crt_partials<Mode>(partials, primes_src, p_inv_src, r2_src);

  for (unsigned long long dst_idx = 0; dst_idx < NumDst; ++dst_idx) {
    const unsigned int src_idx = __ldg(&dst_src_indices[dst_idx]);
    if (src_idx != 0xFFFFFFFFU) {
      dst[dst_idx * n + coeff_idx] =
          __ldg(&src[(unsigned long long)src_idx * n + coeff_idx]);
      continue;
    }

    const T q = __ldg(&primes_dst[dst_idx]);
    const T pinv_q = __ldg(&p_inv_dst[dst_idx]);
    dst[dst_idx * n + coeff_idx] = ren_lift_partials_exact<T, NumSrc>(
        partials, correction, q, pinv_q, &mi_r2_scaled[dst_idx * NumSrc],
        __ldg(&prod_r2_scaled[dst_idx]));
  }
}
