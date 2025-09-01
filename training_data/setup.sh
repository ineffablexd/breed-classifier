#!/bin/bash

echo "============================================"
echo "=    Installing Required Python Packages     ="
echo "============================================"

# List of packages to install
PACKAGES=(
    "tensorflow"
    "Pillow"
    "numpy"
    "scipy"
)

# Loop through the packages and install them using pip
for package in "${PACKAGES[@]}"; do
    echo ""
    echo "--> Installing $package..."
    pip install "$package"
    if [ $? -eq 0 ]; then
        echo "--> Successfully installed $package."
    else
        echo "--> ERROR: Failed to install $package. Please install it manually."
        exit 1
    fi
done

echo ""
echo "============================================"
echo "=        All dependencies installed!         ="
echo "============================================"
echo "You can now proceed to train the model by running 'ineffable.py'."
