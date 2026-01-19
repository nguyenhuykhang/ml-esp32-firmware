#include <Arduino.h>
#include "esp_heap_caps.h"
#include "svm_infer.h"
#include "model_params.h"

#ifdef __has_include
  #if __has_include("test_window.h")
    #include "test_window.h"
    #define HAVE_TEST_WINDOW 1
  #endif
#endif

static float x[ N_FEATURES ];

static void print_mem() {
  size_t free_int = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  size_t min_free_int = heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL);
  size_t free_ps = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
  size_t min_free_ps = heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM);

  Serial.printf("[MEM] free_internal=%u  min_free_internal=%u\n",
                (unsigned)free_int, (unsigned)min_free_int);
  Serial.printf("[MEM] free_psram=%u     min_free_psram=%u\n",
                (unsigned)free_ps, (unsigned)min_free_ps);
}

void setup() {
  Serial.begin(115200);
  delay(300);

  Serial.println("ESP32-S3 SVM");
  Serial.printf("N_FEATURES=%d  N_CLASSES=%d  MODEL_TYPE=%d\n", N_FEATURES, N_CLASSES, MODEL_TYPE);

  // Fill input
#ifdef HAVE_TEST_WINDOW
  for (int i = 0; i < N_FEATURES; i++) x[i] = TEST_WINDOW[i];
  Serial.println("Loaded TEST_WINDOW");
#else
  for (int i = 0; i < N_FEATURES; i++) x[i] = 0.0f;
  Serial.println("No test_window.h found -> using zeros");
#endif

  print_mem();
  (void)svm_predict_class_id(x);

  // latency
  const int N = 500;
  uint32_t tmin = 0xFFFFFFFF, tmax = 0;
  uint64_t tsum = 0;

  for (int k = 0; k < N; k++) {
    uint32_t t0 = micros();
    volatile int cls = svm_predict_class_id(x);
    uint32_t t1 = micros();
    (void)cls;

    uint32_t dt = t1 - t0;
    tsum += dt;
    if (dt < tmin) tmin = dt;
    if (dt > tmax) tmax = dt;
  }

  Serial.printf("[LAT] N=%d avg=%u us min=%u us max=%u us\n",
                N, (unsigned)(tsum / N), (unsigned)tmin, (unsigned)tmax);

  // int pred = svm_predict_class_id(x);
  // Serial.printf("[PRED] class_id=%d  name=%s\n", pred, g_class_names[svm_predict_index(x)]);
  int pred = svm_predict_class_id(x);
  Serial.printf("[PRED] class_id=%d  name=%s\n", pred, g_class_names[pred]);


  print_mem();
}

void loop() {
  delay(1000);
}
