#include "algoat/parallel/ring_buffer.hpp"

int main() {
    // Must fail to compile: Capacity (3) is not a power of 2
    algoat::parallel::SPSCQueue<int, 3> invalid_queue;
    (void)invalid_queue;
    return 0;
}
