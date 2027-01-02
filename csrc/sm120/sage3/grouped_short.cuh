// Copyright 2027 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
namespace grouped {
extern "C" __global__ void __launch_bounds__(256,1) compact_sink(DenseArgs args) {
    full4_dense_core<4,3,160,SinkMode::full>(args);
}
extern "C" __global__ void __launch_bounds__(256,1) compact_plain(DenseArgs args) {
    full4_dense_core<4,3,160,SinkMode::absent>(args);
}

extern "C" __global__ void __launch_bounds__(384,1) medium_sink(DenseArgs args) {
    full4_dense_core<8,3,160,SinkMode::full>(args);
}
extern "C" __global__ void __launch_bounds__(384,1) medium_plain(DenseArgs args) {
    full4_dense_core<8,3,160,SinkMode::absent>(args);
}
}
