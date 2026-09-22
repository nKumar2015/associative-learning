{
  description = "UV managed JAX/CUDA Environment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    nix-gl-host.url = "github:numtide/nix-gl-host";
  };

  outputs = {
    self,
    nixpkgs,
    nix-gl-host,
    ...
  }: let
    system = "x86_64-linux";
    pkgs = import nixpkgs {
      inherit system;
      config = {
        allowUnfree = true;
        cudaSupport = true;
      }; # Required for CUDA/Nvidia drivers
    };
    # Updated to reflect the required JAX ecosystem
    basePackages = [
      "pandas"
      "numpy"
      "scikit-learn"
      "matplotlib"
      "ipython"
      "tqdm"
      "flax"
      "optax"
      "equinox"
      "jaxopt"
    ];
  in {
    devShells.${system}.default = pkgs.mkShell rec {
      name = "jax-research-env";
      packages = with pkgs; [
        cmake
        ninja
        cudaPackages.cudatoolkit
        cudaPackages.cuda_cudart
        cudaPackages.cuda_cupti
        cudaPackages.cuda_nvrtc
        cudaPackages.cuda_nvtx
        cudaPackages.cudnn
        cudaPackages.libcublas
        cudaPackages.libcufft
        cudaPackages.libcurand
        cudaPackages.libcusolver
        cudaPackages.libcusparse
        cudaPackages.libnvjitlink
        cudaPackages.nccl
        nix-gl-host.defaultPackage.${system}
        python312
        zlib
        uv
      ];
      shellHook = ''
        export LD_LIBRARY_PATH=$(nixglhost -p):$LD_LIBRARY_PATH
        export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath packages}:$LD_LIBRARY_PATH"
        export LD_LIBRARY_PATH="${pkgs.stdenv.cc.cc.lib}/lib:$LD_LIBRARY_PATH"

        if [ ! -f pyproject.toml ]; then
          echo "Initializing project from template ..."
          uv init

          echo "Adding JAX with CUDA 12 support ..."
          uv add "jax[cuda12]"

          echo "Adding JAX ecosystem and base pkgs ..."
          uv add ${toString basePackages}
        fi

        uv sync
        source .venv/bin/activate

        echo "JAX ML Environment Loaded"
        python -c "import jax; print(f'JAX devices: {jax.devices()}')"
      '';
    };
  };
}
