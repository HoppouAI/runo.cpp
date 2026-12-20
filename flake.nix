{
  description = "runo.cpp, every music model Runo uses in one C++ server";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";

  outputs =
    { self, nixpkgs }:
    let
      lib = nixpkgs.lib;
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      cudaSystems = [ "x86_64-linux" ];
      forAllSystems = lib.genAttrs systems;
      pkgsFor =
        system:
        import nixpkgs {
          inherit system;
          config.allowUnfree = true;
        };
      date = self.lastModifiedDate or "19700101";
      sourceRev = "${
        self.shortRev or self.dirtyShortRev or "unknown"
      } ${builtins.substring 0 4 date}-${builtins.substring 4 2 date}-${builtins.substring 6 2 date}";
    in
    {
      packages = forAllSystems (
        system:
        let
          pkgs = pkgsFor system;
          runo-cpp = pkgs.callPackage ./nix/package.nix { inherit sourceRev; };
        in
        {
          inherit runo-cpp;
          default = runo-cpp;
        }
        // lib.optionalAttrs (builtins.elem system cudaSystems) {
          runo-cpp-cuda = runo-cpp.override { cudaSupport = true; };
        }
      );

      devShells = forAllSystems (system: {
        default = (pkgsFor system).mkShell {
          inputsFrom = [ self.packages.${system}.runo-cpp ];
        };
      });
    };
}
