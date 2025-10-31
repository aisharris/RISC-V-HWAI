#include <iostream>
#include <vector>
#include <memory>
#include <cmath>
#include <numeric>      // For std::iota
#include <algorithm>    // For std::transform, std::sort, std::min/max
#include <set>          // For std::set
#include <iomanip>      // For std::setw, std::fixed
#include <stdexcept>    // For std::runtime_error
#include <map>          // For std::map for top-n

/**
 * @brief Utility function to print a matrix (for debugging).
 * Based on the matprint function provided.
 * @param m Pointer to the matrix data.
 * @param R Number of rows.
 * @param C Number of columns.
 */
void matprint(const float* m, size_t R, size_t C) {
    std::cout << std::fixed << std::setprecision(4);
    for (size_t i = 0; i < R; ++i) {
        for (size_t j = 0; j < C; ++j) {
            std::cout << std::setw(10) << m[i * C + j] << " ";
        }
        std::cout << std::endl;
    }
}

// --- Matrix Multiplication (Based on User's Kernel) ---

/**
 * @brief 2x2 matrix multiplication kernel.
 * Corrected and generalized from the user-provided code.
 * Multiplies two 2xK rows from m1 with two 2xK rows from m2_T.
 *
 * @param m1 Pointer to the first matrix (N, K).
 * @param m2_T Pointer to the second matrix, transposed (M, K).
 * @param result Pointer to the output matrix (N, M).
 * @param K The common dimension (columns of m1, columns of m2_T).
 * @param M The width of the result matrix (stride for result rows).
 * @param row The starting row index in m1 and result.
 * @param col The starting row index in m2_T (col index in result).
 */
void kernel_2x2(const float* m1, const float* m2_T, float* result,
                size_t K, size_t M,
                size_t row, size_t col)
{
    // Pointers to the start of the two rows in m1
    const float* m1_row1 = m1 + row * K;
    const float* m1_row2 = m1 + (row + 1) * K;

    // Pointers to the start of the two rows in m2_T (which correspond to columns in m2)
    const float* m2_T_row1 = m2_T + col * K;
    const float* m2_T_row2 = m2_T + (col + 1) * K;

    float res11 = 0, res12 = 0, res21 = 0, res22 = 0;

    // Sum over the common dimension K
    for (size_t i = 0; i < K; ++i) {
        float a0 = m1_row1[i];
        float a1 = m1_row2[i];
        float b0 = m2_T_row1[i];
        float b1 = m2_T_row2[i];

        res11 += a0 * b0;
        res12 += a0 * b1;
        res21 += a1 * b0;
        res22 += a1 * b1;
    }

    // Store the 2x2 result block
    result[row * M + col] = res11;
    result[row * M + col + 1] = res12;
    result[(row + 1) * M + col] = res21;
    result[(row + 1) * M + col + 1] = res22;
}

/**
 * @brief General matrix multiplication (N, K) * (K, M) = (N, M).
 * Uses the 2x2 blocking kernel provided by the user.
 *
 * @param m1 Pointer to the first matrix (N, K).
 * @param m2 Pointer to the second matrix (K, M).
 * @param result Pointer to the output matrix (N, M).
 * @param N Rows of m1, Rows of result.
 * @param K Columns of m1, Rows of m2.
 * @param M Columns of m2, Columns of result.
 */
void matmul(const float* m1, const float* m2, float* result,
            size_t N, size_t K, size_t M)
{
    // Transpose m2 into m2_T (M, K) for cache-friendly kernel access
    auto m2_T_ptr = std::make_unique<float[]>(M * K);
    float* m2_T = m2_T_ptr.get();
    for (size_t i = 0; i < K; ++i) {
        for (size_t j = 0; j < M; ++j) {
            m2_T[j * K + i] = m2[i * M + j];
        }
    }

    // Main loops with 2x2 blocking
    for (size_t i = 0; i < N; i += 2) {
        for (size_t j = 0; j < M; j += 2) {
            // Check if we have a full 2x2 block
            if (i + 1 < N && j + 1 < M) {
                kernel_2x2(m1, m2_T, result, K, M, i, j);
            } else {
                // Fallback for edge cases (odd N or M)
                for(size_t ii = i; ii < std::min(i + 2, N); ++ii) {
                    for(size_t jj = j; jj < std::min(j + 2, M); ++jj) {
                        float sum = 0;
                        const float* m1_row = m1 + ii * K;
                        const float* m2_T_row = m2_T + jj * K;
                        for(size_t kk = 0; kk < K; ++kk) {
                            sum += m1_row[kk] * m2_T_row[kk];
                        }
                        result[ii * M + jj] = sum;
                    }
                }
            }
        }
    }
}

// --- Attention Helper Functions ---

/**
 * @brief In-place ReLU activation function.
 * @param m Pointer to the data.
 * @param size Number of elements.
 */
void relu(float* m, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        if (m[i] < 0) m[i] = 0;
    }
}


/**
 * @brief "Compresses" tokens into blocks using an MLP, then averages.
 * This simulates the \varphi (phi) function from the paper (Sec 3.3.1, Eq 7).
 *
 * @param K_head (S_kv, D_k) Key matrix for one head.
 * @param K_cmp (Num_blocks, D_k) Output compressed key matrix.
 * @param W1 (D_k, D_h) Weight matrix for MLP layer 1.
 * @param b1 (D_h) Bias vector for MLP layer 1.
 * @param W2 (D_h, D_k) Weight matrix for MLP layer 2.
 * @param b2 (D_k) Bias vector for MLP layer 2.
 * @param S_kv Sequence length of K.
 * @param D_k Head dimension.
 * @param D_h MLP hidden dimension.
 * @param compression_block_size The size of each block (l).
 * @param compression_stride The stride between blocks (d).
 * @return The number of compressed blocks created.
 */
size_t mlp_blocks(const float* K_head, float* K_cmp,
                  const float* W1, const float* b1, const float* W2, const float* b2,
                  size_t S_kv, size_t D_k, size_t D_h,
                  size_t compression_block_size, size_t compression_stride)
{
    // Calculate num_blocks based on paper: floor((t-l)/d) + 1
    size_t num_blocks = 0;
    if (S_kv < compression_block_size) {
        num_blocks = 1; // Always at least one block
    } else {
        num_blocks = (S_kv - compression_block_size) / compression_stride + 1;
    }
    
    // Add a final block if the stride doesn't perfectly cover the end
    if (S_kv > (num_blocks - 1) * compression_stride + compression_block_size) {
        num_blocks++;
    }


    // Allocate buffers ONCE for MLP intermediate steps
    auto h = std::make_unique<float[]>(D_h);           // Hidden layer (1, D_h)
    auto k_processed = std::make_unique<float[]>(D_k); // Processed token (1, D_k)

    // Loop over each *output block*
    for(size_t i = 0; i < num_blocks; ++i) {
        // block_start follows the stride (d)
        size_t block_start = i * compression_stride;
        // block_end is block_start + block_size (l)
        size_t block_end = std::min(block_start + compression_block_size, S_kv);
        size_t actual_len = block_end - block_start;

        float* cmp_row = K_cmp + i * D_k; // Pointer to the output row
        std::fill(cmp_row, cmp_row + D_k, 0.0f);

        if (actual_len == 0) continue;

        // Loop over the original keys *within this block*
        for(size_t t = block_start; t < block_end; ++t) {
            const float* k_row = K_head + t * D_k; // Input token (1, D_k)

            // --- Apply 2-Layer MLP ---
            // 1. Layer 1: h = k_row @ W1 + b1
            matmul(k_row, W1, h.get(), 1, D_k, D_h);
            for(size_t d = 0; d < D_h; ++d) h.get()[d] += b1[d];

            // 2. ReLU(h)
            relu(h.get(), D_h);

            // 3. Layer 2: k_processed = h @ W2 + b2
            matmul(h.get(), W2, k_processed.get(), 1, D_h, D_k);
            for(size_t d = 0; d < D_k; ++d) k_processed.get()[d] += b2[d];
            
            // --- Accumulate (Sum Pool) ---
            // Add the MLP-processed token to the sum for this block
            for(size_t d = 0; d < D_k; ++d) {
                cmp_row[d] += k_processed.get()[d];
            }
        }

        // --- Average (Average Pool) ---
        // Divide the summed block by the number of tokens to get the average
        for(size_t d = 0; d < D_k; ++d) {
            cmp_row[d] /= static_cast<float>(actual_len);
        }
    }
    return num_blocks;
}

/**
 * @brief Computes in-place softmax over the last dimension of a matrix.
 * @param m Pointer to the matrix data.
 * @param R Number of rows.
 * @param C Number of columns (last dimension).
 */
void softmax(float* m, size_t R, size_t C) {
    for (size_t i = 0; i < R; ++i) {
        float* row = m + i * C;
        
        // Find max for numerical stability
        float max_val = row[0];
        for (size_t j = 1; j < C; ++j) {
            if (row[j] > max_val) max_val = row[j];
        }

        // Exponentiate and sum
        float sum = 0.0f;
        for (size_t j = 0; j < C; ++j) {
            row[j] = std::exp(row[j] - max_val);
            sum += row[j];
        }

        // Normalize
        for (size_t j = 0; j < C; ++j) {
            row[j] /= sum;
        }
    }
}

/**
 * @brief Finds the indices of the top N values in a vector.
 * @param scores Pointer to the scores (Num_blocks).
 * @param num_scores Length of the scores array.
 * @param n The number of top indices to find.
 * @return A std::set<size_t> containing the top N indices.
 */
std::set<size_t> find_top_n_indices(const float* scores, size_t num_scores, size_t n) {
    std::vector<std::pair<float, size_t>> indexed_scores;
    for(size_t i = 0; i < num_scores; ++i) {
        indexed_scores.push_back({scores[i], i});
    }

    // Partial sort to get the top N
    std::partial_sort(indexed_scores.begin(), indexed_scores.begin() + std::min(n, num_scores), indexed_scores.end(), std::greater<std::pair<float, size_t>>());

    std::set<size_t> top_indices;
    for(size_t i = 0; i < std::min(n, num_scores); ++i) {
        top_indices.insert(indexed_scores[i].second);
    }
    return top_indices;
}

/**
 * @brief Copies selected blocks from a source matrix to a sparse matrix.
 * @param source (S_kv, D) The full K or V head matrix.
 * @param sparse (S_sparse, D) The destination matrix.
 * @param block_indices A set of block indices to copy.
 * @param S_kv Original sequence length.
 * @param D Head dimension.
 * @param selection_block_size Length of each block (l').
 * @return The total number of tokens copied (S_sparse).
 */
size_t copy_blocks_to_sparse(const float* source, float* sparse,
                             const std::set<size_t>& block_indices,
                             size_t S_kv, size_t D, size_t selection_block_size)
{
    size_t sparse_token_count = 0;
    for(size_t block_idx : block_indices) {
        size_t block_start = block_idx * selection_block_size;
        size_t block_end = std::min(block_start + selection_block_size, S_kv);
        
        size_t num_tokens_in_block = block_end - block_start;
        if (num_tokens_in_block == 0) continue;

        const float* src_ptr = source + block_start * D;
        float* dst_ptr = sparse + sparse_token_count * D;
        
        std::copy(src_ptr, src_ptr + num_tokens_in_block * D, dst_ptr);
        sparse_token_count += num_tokens_in_block;
    }
    return sparse_token_count;
}


// --- Main GQA + NSA Function ---

/**
 * @brief Performs Grouped Query Attention with Native Sparse Attention.
 * Implements the algorithm from Sec 3.3 of the NSA paper, combined with GQA.
 */
void grouped_query_native_sparse_attention(
    const float* Q, const float* K, const float* V, float* Output,
    const float* W1, const float* b1, const float* W2, const float* b2,
    size_t B, size_t S_q, size_t S_kv, size_t H_q, size_t H_kv, size_t D_k, size_t D_v, size_t D_h,
    size_t compression_block_size, size_t compression_stride,
    size_t selection_block_size, size_t num_selected_blocks, size_t sliding_window_size)
{
    if (H_q % H_kv != 0) {
        throw std::runtime_error("H_q must be divisible by H_kv");
    }
    if (selection_block_size % compression_stride != 0) {
        // This logic assumes perfect alignment for score mapping
        throw std::runtime_error("Selection block size must be divisible by compression stride");
    }

    size_t G = H_q / H_kv; // Number of query groups
    float scale = 1.0f / std::sqrt(static_cast<float>(D_k));
    
    // --- Pre-calculate sizes and indices ---
    size_t max_cmp_blocks = (S_kv + compression_stride - 1) / compression_stride; // Estimate
    auto K_cmp = std::make_unique<float[]>(max_cmp_blocks * D_k);
    
    size_t num_sel_blocks = (S_kv + selection_block_size - 1) / selection_block_size;
    
    std::set<size_t> window_indices;
    size_t window_start_token = (S_kv > sliding_window_size) ? (S_kv - sliding_window_size) : 0;
    size_t window_start_block = window_start_token / selection_block_size;
    for(size_t i = window_start_block; i < num_sel_blocks; ++i) {
        window_indices.insert(i);
    }
    
    // Max sparse size = (top_n + window) blocks
    size_t max_sparse_blocks = num_selected_blocks + window_indices.size();
    size_t max_sparse_tokens = std::min(max_sparse_blocks * selection_block_size, S_kv);

    // --- Allocate Buffers ---
    auto S_cmp_groups = std::make_unique<float[]>(G * max_cmp_blocks);
    auto P_cmp_groups = std::make_unique<float[]>(G * max_cmp_blocks);
    auto P_cmp_group_summed = std::make_unique<float[]>(max_cmp_blocks);
    auto P_importance = std::make_unique<float[]>(num_sel_blocks);
    
    auto K_sparse_t = std::make_unique<float[]>(max_sparse_tokens * D_k);
    auto V_sparse_t = std::make_unique<float[]>(max_sparse_tokens * D_v);
    auto S_t_groups = std::make_unique<float[]>(G * max_sparse_tokens);
    auto P_t_groups = std::make_unique<float[]>(G * max_sparse_tokens);
    auto O_t_groups = std::make_unique<float[]>(G * D_v);

    // --- Start Loops ---
    // Loop over Batch
    for (size_t b = 0; b < B; ++b) {
        // Loop over KV Heads
        for (size_t h = 0; h < H_kv; ++h) {
            
            // Get pointers to the K/V data for this batch and head
            const float* K_h = K + (b * S_kv * H_kv * D_k) + (h * D_k);
            const float* V_h = V + (b * S_kv * H_kv * D_v) + (h * D_v);

            // Step 5.A: Compression (once per K/V head)
            size_t num_cmp_blocks = mlp_blocks(K_h, K_cmp.get(), W1, b1, W2, b2, S_kv, D_k, D_h,
                                               compression_block_size, compression_stride);

            // Loop over Query Tokens
            for (size_t t = 0; t < S_q; ++t) {
                
                const float* q_t_groups = Q + (b * S_q * H_q * D_k) + (t * H_q * D_k) + (h * G * D_k);
                
                // Step 5.A (continued): Get Importance Scores
                // S_cmp_groups = q_t_groups @ K_cmp^T
                // (G, D_k) @ (D_k, num_cmp_blocks) -> (G, num_cmp_blocks)
                matmul(q_t_groups, K_cmp.get(), S_cmp_groups.get(), G, D_k, num_cmp_blocks);
                
                std::copy(S_cmp_groups.get(), S_cmp_groups.get() + G * num_cmp_blocks, P_cmp_groups.get());
                softmax(P_cmp_groups.get(), G, num_cmp_blocks);
                
                // Step 5.B: Group-Shared Importance (Eq 10)
                // Sum scores across all groups G
                // P_cmp_group_summed is (num_cmp_blocks)
                std::fill(P_cmp_group_summed.get(), P_cmp_group_summed.get() + num_cmp_blocks, 0.0f);
                for(size_t g = 0; g < G; ++g) {
                    for(size_t i = 0; i < num_cmp_blocks; ++i) {
                        P_cmp_group_summed.get()[i] += P_cmp_groups.get()[g * num_cmp_blocks + i];
                    }
                }

                // --- Map Compression Scores to Selection Scores ---
                // (As per Sec 3.3.2, for l' != l)
                // Map P_cmp_group_summed (num_cmp_blocks) -> P_importance (num_sel_blocks)
                std::fill(P_importance.get(), P_importance.get() + num_sel_blocks, 0.0f);
                size_t cmp_blocks_per_sel_block = selection_block_size / compression_stride;

                for(size_t i = 0; i < num_sel_blocks; ++i) {
                    size_t cmp_start_idx = i * cmp_blocks_per_sel_block;
                    size_t cmp_end_idx = std::min(cmp_start_idx + cmp_blocks_per_sel_block, num_cmp_blocks);
                    
                    float score_sum = 0.0f;
                    for (size_t j = cmp_start_idx; j < cmp_end_idx; ++j) {
                        score_sum += P_cmp_group_summed.get()[j];
                    }
                    P_importance.get()[i] = score_sum;
                }

                // Step 5.C: Find Top-n Blocks
                // Uses P_importance (num_sel_blocks) to find top N selection blocks
                std::set<size_t> selected_indices = find_top_n_indices(P_importance.get(), num_sel_blocks, num_selected_blocks);
                
                // Step 5.D: Add Sliding Window Blocks
                selected_indices.insert(window_indices.begin(), window_indices.end());

                // Step 5.E: Build Sparse K_t and V_t
                size_t S_sparse = copy_blocks_to_sparse(K_h, K_sparse_t.get(), selected_indices, S_kv, D_k, selection_block_size);
                copy_blocks_to_sparse(V_h, V_sparse_t.get(), selected_indices, S_kv, D_v, selection_block_size);

                if (S_sparse == 0) { // Safety check
                    std::fill(O_t_groups.get(), O_t_groups.get() + G * D_v, 0.0f);
                } else {
                    // Step 5.F: Compute Attention for query t
                    // S_t_groups = q_t_groups @ K_sparse_t^T
                    // (G, D_k) @ (D_k, S_sparse) -> (G, S_sparse)
                    matmul(q_t_groups, K_sparse_t.get(), S_t_groups.get(), G, D_k, S_sparse);

                    // Scale
                    std::transform(S_t_groups.get(), S_t_groups.get() + G * S_sparse, S_t_groups.get(),
                                   [scale](float x) { return x * scale; });

                    // Softmax
                    std::copy(S_t_groups.get(), S_t_groups.get() + G * S_sparse, P_t_groups.get());
                    softmax(P_t_groups.get(), G, S_sparse);

                    // O_t_groups = P_t_groups @ V_sparse_t
                    // (G, S_sparse) @ (S_sparse, D_v) -> (G, D_v)
                    matmul(P_t_groups.get(), V_sparse_t.get(), O_t_groups.get(), G, S_sparse, D_v);
                }

                // Step 5.G: Store Output
                // Find pointer to Output[b, t, h*G, :]
                float* out_ptr = Output + (b * S_q * H_q * D_v) + (t * H_q * D_v) + (h * G * D_v);
                std::copy(O_t_groups.get(), O_t_groups.get() + G * D_v, out_ptr);

            } // end loop over t (query tokens)
        } // end loop over h (KV heads)
    } // end loop over b (batch)
}


// --- Main Driver Function ---

int main() {
    // --- Configuration ---
    size_t B = 1;       // Batch size
    size_t S_q = 8;     // Query sequence length
    size_t S_kv = 1024; // Key/Value sequence length (context), increased to show effect
    size_t H_q = 8;     // Query heads
    size_t H_kv = 2;    // KV heads (GQA)
    size_t D_k = 32;    // Key dimension
    size_t D_v = 32;    // Value dimension
    size_t D_h = D_k * 2; // MLP hidden dim

    // --- NSA Hyperparameters (from Paper Sec 4.1) ---
    const size_t compression_block_size = 32;  // l
    const size_t compression_stride = 16;      // d
    const size_t selection_block_size = 64;    // l'
    const size_t num_selected_blocks = 16;     // n
    const size_t sliding_window_size = 512;    // w
    // --- End Hyperparameters ---

    std::cout << "--- Grouped Query Native Sparse Attention (Paper Params) ---" << std::endl;
    std::cout << "Config: B=" << B << ", S_q=" << S_q << ", S_kv=" << S_kv
              << ", H_q=" << H_q << ", H_kv=" << H_kv << ", D_k=" << D_k << ", D_h=" << D_h << std::endl;
    std::cout << "NSA Config: l=" << compression_block_size << ", d=" << compression_stride
              << ", l'=" << selection_block_size << ", n=" << num_selected_blocks
              << ", w=" << sliding_window_size << std::endl;
    std::cout << "------------------------------------------------------------" << std::endl;

    // --- Allocate Tensors ---
    size_t q_size = B * S_q * H_q * D_k;
    size_t k_size = B * S_kv * H_kv * D_k;
    size_t v_size = B * S_kv * H_kv * D_v;
    size_t out_size = B * S_q * H_q * D_v;

    auto Q_ptr = std::make_unique<float[]>(q_size);
    auto K_ptr = std::make_unique<float[]>(k_size);
    auto V_ptr = std::make_unique<float[]>(v_size);
    auto Out_ptr = std::make_unique<float[]>(out_size);

    // --- Allocate MLP Weights ---
    auto W1_ptr = std::make_unique<float[]>(D_k * D_h);
    auto b1_ptr = std::make_unique<float[]>(D_h);
    auto W2_ptr = std::make_unique<float[]>(D_h * D_k);
    auto b2_ptr = std::make_unique<float[]>(D_k);

    // --- Initialize Tensors ---
    // Fill with simple test data
    std::iota(Q_ptr.get(), Q_ptr.get() + q_size, 0.0f);
    std::iota(K_ptr.get(), K_ptr.get() + k_size, 0.0f);
    std::iota(V_ptr.get(), V_ptr.get() + v_size, 0.0f);
    
    // Init weights with "random" (sequential) data
    std::iota(W1_ptr.get(), W1_ptr.get() + D_k * D_h, 0.5f);
    std::fill(b1_ptr.get(), b1_ptr.get() + D_h, 0.1f);
    std::iota(W2_ptr.get(), W2_ptr.get() + D_h * D_k, -0.5f);
    std::fill(b2_ptr.get(), b2_ptr.get() + D_k, 0.0f);

    // Scale down to prevent large softmax values
    auto scale_func = [](float x){ return x * 0.01f; };
    std::transform(Q_ptr.get(), Q_ptr.get() + q_size, Q_ptr.get(), scale_func);
    std::transform(K_ptr.get(), K_ptr.get() + k_size, K_ptr.get(), scale_func);
    std::transform(V_ptr.get(), V_ptr.get() + v_size, V_ptr.get(), scale_func);
    std::transform(W1_ptr.get(), W1_ptr.get() + D_k * D_h, W1_ptr.get(), scale_func);
    std::transform(W2_ptr.get(), W2_ptr.get() + D_h * D_k, W2_ptr.get(), scale_func);
    std::fill(Out_ptr.get(), Out_ptr.get() + out_size, 0.0f);

    // --- Run GQA-NSA ---
    try {
        grouped_query_native_sparse_attention(
            Q_ptr.get(), K_ptr.get(), V_ptr.get(), Out_ptr.get(),
            W1_ptr.get(), b1_ptr.get(), W2_ptr.get(), b2_ptr.get(),
            B, S_q, S_kv, H_q, H_kv, D_k, D_v, D_h,
            compression_block_size, compression_stride,
            selection_block_size, num_selected_blocks, sliding_window_size
        );
        
        std::cout << "GQA-NSA (Paper Params) computation successful." << std::endl;
        std::cout << "--- Output Tensor (First Head, First Query) ---" << std::endl;
        // Print Output[0, 0, 0, :]
        matprint(Out_ptr.get(), 1, D_v);
        
        std::cout << "\n--- Output Tensor (Last Head, Last Query) ---" << std::endl;
        // Print Output[0, S_q-1, H_q-1, :]
        float* last_vec = Out_ptr.get() + ((S_q - 1) * H_q * D_v) + ((H_q - 1) * D_v);
        matprint(last_vec, 1, D_v);

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}

