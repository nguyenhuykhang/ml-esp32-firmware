#include <Arduino.h>
#include "esp_heap_caps.h"

#include "model_data.h"
#include "test_window_f32.h"

#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"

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

constexpr int kArenaSize = 512 * 1024;

static uint8_t* tensor_arena = nullptr;

static tflite::MicroInterpreter* interpreter = nullptr;
static TfLiteTensor* input = nullptr;
static TfLiteTensor* output = nullptr;

// Make TFLM errors visible on Serial
class SerialErrorReporter : public tflite::ErrorReporter {
 public:
  int Report(const char* format, va_list args) override {
    char buf[256];
    vsnprintf(buf, sizeof(buf), format, args);
    Serial.println(buf);
    return 0;
  }
};
static SerialErrorReporter serial_reporter;

void setup() {
  Serial.begin(115200);
  delay(300);
  Serial.println("\nESP32-S3 TFLite Micro HAR CNN (INT8)");

  print_mem();

  tensor_arena = (uint8_t*)heap_caps_malloc(kArenaSize, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!tensor_arena) {
    Serial.println("Failed to allocate tensor_arena in PSRAM");
    while (1) delay(1000);
  }
 
  if (((uintptr_t)tensor_arena & 0xF) != 0) {
    Serial.println("Warning: tensor_arena not 16-byte aligned");
  }

  const tflite::Model* model = tflite::GetModel(har_cnn_int8_tflite);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("Schema mismatch: %d vs %d\n", model->version(), TFLITE_SCHEMA_VERSION);
    while (1) delay(1000);
  }

  static tflite::MicroMutableOpResolver<12> resolver;
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();     
  resolver.AddMaxPool2D();
  resolver.AddAveragePool2D();     
  resolver.AddReshape();
  resolver.AddFullyConnected();
  resolver.AddSoftmax();

  // resolver.AddQuantize();
  // resolver.AddDequantize();

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kArenaSize, &serial_reporter);
  interpreter = &static_interpreter;

  TfLiteStatus a = interpreter->AllocateTensors();
  if (a != kTfLiteOk) {
    Serial.println("AllocateTensors() failed (see errors above).");
    print_mem();
    Serial.printf("[ARENA] size=%u bytes\n", (unsigned)kArenaSize);
    while (1) delay(1000);
  }

  #ifdef TFLITE_MICRO_INTERPRETER_H_
  Serial.printf("[ARENA] used=%u / %u bytes\n",
                (unsigned)interpreter->arena_used_bytes(), (unsigned)kArenaSize);
  #endif

  input = interpreter->input(0);
  output = interpreter->output(0);

  Serial.printf("Input type=%d dims=%d\n", input->type, input->dims->size);
  for (int i = 0; i < input->dims->size; i++) Serial.printf("  dim[%d]=%d\n", i, input->dims->data[i]);
  Serial.printf("Output type=%d\n", output->type);

  // Fill input test window
  if (input->type == kTfLiteInt8) {
    const float scale = input->params.scale;
    const int zero = input->params.zero_point;
    for (int i = 0; i < TEST_LEN; i++) {
      int q = (int)lrintf(TEST_WINDOW[i] / scale) + zero;
      if (q < -128) q = -128;
      if (q > 127) q = 127;
      input->data.int8[i] = (int8_t)q;
    }
  } else if (input->type == kTfLiteFloat32) {
    for (int i = 0; i < TEST_LEN; i++) input->data.f[i] = TEST_WINDOW[i];
  } else {
    Serial.println("Unexpected input type.");
    while (1) delay(1000);
  }

  // Warmup + latency
  (void)interpreter->Invoke();

  const int N = 200;
  uint32_t tmin = 0xFFFFFFFF, tmax = 0;
  uint64_t tsum = 0;

  for (int k = 0; k < N; k++) {
    uint32_t t0 = micros();
    TfLiteStatus st = interpreter->Invoke();
    uint32_t t1 = micros();
    if (st != kTfLiteOk) {
      Serial.println("Invoke failed.");
      break;
    }
    uint32_t dt = t1 - t0;
    tsum += dt;
    if (dt < tmin) tmin = dt;
    if (dt > tmax) tmax = dt;
  }
  Serial.printf("[LAT] N=%d avg=%u us min=%u us max=%u us\n",
                N, (unsigned)(tsum / N), (unsigned)tmin, (unsigned)tmax);

  // Prediction
  int pred = 0;
  float best = -1e9f;

  if (output->type == kTfLiteInt8) {
    float os = output->params.scale;
    int oz = output->params.zero_point;
    for (int i = 0; i < 6; i++) {
      float v = (output->data.int8[i] - oz) * os;
      if (v > best) { best = v; pred = i; }
    }
  } else {
    for (int i = 0; i < 6; i++) {
      float v = output->data.f[i];
      if (v > best) { best = v; pred = i; }
    }
  }

  const char* names[6] = {"WALKING","WALKING_UPSTAIRS","WALKING_DOWNSTAIRS","SITTING","STANDING","LAYING"};
  Serial.printf("[PRED] idx=%d name=%s score=%f\n", pred, names[pred], best);

  print_mem();
  Serial.printf("[ARENA] size=%u bytes\n", (unsigned)kArenaSize);
}

void loop() { delay(1000); }
