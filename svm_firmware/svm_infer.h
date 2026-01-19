#pragma once
#include <cstdint>

int svm_predict_index(const float* x);
int svm_predict_class_id(const float* x);
int svm_predict_scores(const float* x, float* out_scores);
