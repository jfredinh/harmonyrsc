{
  description = "Harmony batch correction using RAPIDS on NixOS";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
        };
      in
      {
        devShells.default = pkgs.mkShell {
          packages = with pkgs; [
            pixi
            linuxPackages.nvidia_x11
          ];

          shellHook = ''
            echo "HarmonyRSC Development Environment"
            echo ""
            echo "Harmony batch correction using RAPIDS"
            echo ""
            echo "Usage:"
            echo "  pixi shell          # Default RAPIDS environment"
            echo "  pixi shell -e rapids  # Explicit RAPIDS environment"
            echo "  pixi run python harmonyrsc.py <input> <output> <batch_key>"
          '';

          LD_LIBRARY_PATH = "${pkgs.lib.makeLibraryPath [
            pkgs.linuxPackages.nvidia_x11
          ]}";
        };
      });
}
