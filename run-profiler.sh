rm -rf profile.trace

xcrun xctrace record \
    --template 'Time Profiler' \
    --output profile.trace \
    --launch -- ./build/training_dots_classification
