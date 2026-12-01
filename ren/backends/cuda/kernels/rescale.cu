#include "common.cuh"

/**
 * @brief Rounded coefficient-domain rescale for quotient and mixed bases.
 *
 * Each thread computes round(A*x/B) for one coefficient x. A is the product
 * of the added primes and B is the product of the removed primes p_i.
 * From the CRT partials t_i of A*x mod B, compute rank = round(sum_i t_i/p_i)
 * once. Each output prime q uses (A/B)*x + rank - sum_i t_i/p_i modulo q.
 * For an added prime, q divides A, so the first term is zero.
 *
 * @param src input polynomial in coefficient domain over the source basis.
 * @param dst output polynomial in coefficient domain over the destination basis.
 * @param n number of coefficients in the polynomial.
 * @param removed_primes removed primes in removed-basis order.
 * @param dst_primes destination primes in destination-basis order.
 * @param removed_p_inv Montgomery reduction constants for the removed primes.
 * @param removed_r2 squared Montgomery radix modulo each removed prime.
 * @param dst_p_inv Montgomery reduction constants for the destination primes.
 * @param removed_src_indices source-basis indices for the removed primes.
 * @param shared_src_indices source row for each shared term. Added primes have zero shared scale.
 * @param partial_scale_mont A/(B/p_i) in Montgomery form modulo each removed p_i.
 * @param shared_scale_mont A/B in Montgomery form modulo each destination q.
 * @param neg_inv_r2 -R^2/p_i modulo q in destination-major order.
 * @param dst_r2 squared Montgomery radix modulo each destination q.
 */
template <typename T, unsigned long long NumRemoved, unsigned long long NumDst>
__global__ void
ren_rescale(const T *__restrict__ src, T *__restrict__ dst,
            unsigned long long n, const T *__restrict__ removed_primes,
            const T *__restrict__ dst_primes,
            const T *__restrict__ removed_p_inv,
            const T *__restrict__ dst_p_inv, const T *__restrict__ removed_r2,
            const unsigned int *__restrict__ removed_src_indices,
            const unsigned int *__restrict__ shared_src_indices,
            const T *__restrict__ partial_scale_mont,
            const T *__restrict__ shared_scale_mont,
            const T *__restrict__ neg_inv_r2, const T *__restrict__ dst_r2) {
  static_assert(NumRemoved > 0, "NumRemoved must be positive");
  static_assert(NumDst > 0, "NumDst must be positive");

  const unsigned long long coeff_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (coeff_idx >= n)
    return;

  T partials[NumRemoved];
  for (unsigned long long removed_idx = 0; removed_idx < NumRemoved;
       ++removed_idx) {
    const unsigned int src_idx = __ldg(&removed_src_indices[removed_idx]);
    const T b = __ldg(&removed_primes[removed_idx]);
    const T pinv_b = __ldg(&removed_p_inv[removed_idx]);
    const T a_b = __ldg(&src[(unsigned long long)src_idx * n + coeff_idx]);

#if DEBUG >= 1
    assert((unsigned long long)a_b < (unsigned long long)b);
#endif

    partials[removed_idx] =
        ren_mont_mul(a_b, __ldg(&partial_scale_mont[removed_idx]), b, pinv_b);
  }

  const unsigned int rank = ren_decode_crt_partials<RenResidueMode::Balanced>(
      partials, removed_primes, removed_p_inv, removed_r2);

  for (unsigned long long dst_idx = 0; dst_idx < NumDst; ++dst_idx) {
    const T q = __ldg(&dst_primes[dst_idx]);
    const T pinv_q = __ldg(&dst_p_inv[dst_idx]);
    const unsigned int src_idx = __ldg(&shared_src_indices[dst_idx]);

    const T shared = __ldg(&src[(unsigned long long)src_idx * n + coeff_idx]);
    const T scale = __ldg(&shared_scale_mont[dst_idx]);
#if DEBUG >= 1
    assert(scale == 0 || shared < q);
#endif
    // The shared product is below q^2 and rank <= NumRemoved < R/2.
    using Wide = typename RenWord<T>::wide_t;
    const Wide initial =
        (Wide)shared * scale + (Wide)rank * __ldg(&dst_r2[dst_idx]);
    dst[dst_idx * n + coeff_idx] = ren_mont_dot(
        partials, q, pinv_q, &neg_inv_r2[dst_idx * NumRemoved], initial);
  }
}
