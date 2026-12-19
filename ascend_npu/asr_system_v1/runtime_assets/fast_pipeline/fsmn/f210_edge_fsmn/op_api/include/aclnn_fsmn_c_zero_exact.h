
/*
 * calution: this file was generated automaticlly donot change it.
*/

#ifndef ACLNN_FSMN_CZERO_EXACT_H_
#define ACLNN_FSMN_CZERO_EXACT_H_

#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

/* funtion: aclnnFsmnCZeroExactGetWorkspaceSize
 * parameters :
 * x : required
 * weights : required
 * indices : required
 * out : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
__attribute__((visibility("default")))
aclnnStatus aclnnFsmnCZeroExactGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *weights,
    const aclTensor *indices,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* funtion: aclnnFsmnCZeroExact
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
__attribute__((visibility("default")))
aclnnStatus aclnnFsmnCZeroExact(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
