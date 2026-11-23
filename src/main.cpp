// Bean Talk entry point. Placeholder until the serial baseline (step 2) lands.
#include <cstdio>

int main(int argc, char** argv) {
    const char* config = argc > 1 ? argv[1] : "data/default.ini";
    std::printf("bean_talk: config %s (simulation not implemented yet)\n", config);
    return 0;
}
