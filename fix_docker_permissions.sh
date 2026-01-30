#!/bin/bash
# Fix Docker permissions

echo "════════════════════════════════════════════════════════"
echo "           Docker Permission Fix"
echo "════════════════════════════════════════════════════════"
echo ""
echo "Your user needs permission to access Docker."
echo ""
echo "Option 1: Add your user to the docker group (recommended)"
echo "  sudo usermod -aG docker $USER"
echo "  newgrp docker  # or log out and back in"
echo ""
echo "Option 2: Use sudo for Docker commands"
echo "  sudo ./setup.sh"
echo "  sudo ./run_docker.sh"
echo ""
echo "Which option would you like?"
echo "1) Add user to docker group (recommended)"
echo "2) Show me the sudo commands"
echo "3) Exit"
echo ""
read -p "Choice [1]: " choice
choice=${choice:-1}

case $choice in
  1)
    echo ""
    echo "Adding $USER to docker group..."
    sudo usermod -aG docker $USER
    echo ""
    echo "✅ Done! Now run ONE of these:"
    echo ""
    echo "  newgrp docker  # Activate new group in current shell"
    echo "  OR"
    echo "  Log out and log back in"
    echo ""
    echo "Then run: ./setup.sh"
    ;;
  2)
    echo ""
    echo "Run Docker commands with sudo:"
    echo ""
    echo "  sudo docker build -t soundsort:latest ."
    echo "  sudo docker run -it --rm --gpus all -v \"\$PWD:/app\" ..."
    echo ""
    echo "Or run the scripts with sudo:"
    echo "  sudo ./setup.sh"
    echo "  sudo ./run_docker.sh"
    ;;
  3)
    echo "Exiting."
    exit 0
    ;;
  *)
    echo "Invalid choice."
    exit 1
    ;;
esac
