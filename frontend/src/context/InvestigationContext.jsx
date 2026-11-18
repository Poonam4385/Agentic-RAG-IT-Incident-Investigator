import { createContext, useContext, useMemo, useState } from "react";

const InvestigationContext = createContext(null);

export function InvestigationProvider({ children }) {
  const [latest, setLatest] = useState(null);
  const value = useMemo(
    () => ({
      latest,
      saveLatest(response) {
        setLatest({ response, receivedAt: new Date() });
      },
    }),
    [latest],
  );

  return (
    <InvestigationContext.Provider value={value}>
      {children}
    </InvestigationContext.Provider>
  );
}

export function useInvestigationSession() {
  const context = useContext(InvestigationContext);
  if (!context) {
    throw new Error(
      "useInvestigationSession must be used within InvestigationProvider.",
    );
  }
  return context;
}
