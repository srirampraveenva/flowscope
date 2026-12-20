import { createContext, useContext, type Dispatch } from "react";
import type { Action, State } from "./store";

export interface Store {
  state: State;
  dispatch: Dispatch<Action>;
}

export const StoreContext = createContext<Store | null>(null);

export function useStore(): Store {
  const s = useContext(StoreContext);
  if (!s) throw new Error("StoreContext missing");
  return s;
}
