// KOM-1471: the one compiled mate-solver module this realm holds. It is null
// until a host calls registerMateSolver() (src/mate.ts). The engine reads it
// here, so nothing on the engine's side imports the module's bytes.

let registered: WebAssembly.Module | null = null;

export function registeredMateModule(): WebAssembly.Module | null {
  return registered;
}

export function setRegisteredMateModule(module: WebAssembly.Module): void {
  registered = module;
}

// For the tests; no package entry re-exports it.
export function _resetMateRegistryForTests(): void {
  registered = null;
}
