"""Start the stock visualizer with a local view for custom global planners."""

if __name__ == "__main__":
    from avlite.__main__ import main
    from avlite.c60_apps import c61_app_strategy

    # AVLite 0.6.7 constructs every registered plot, including hidden panes.
    # Its global pane only accepts three built-in planner names. Keep the
    # native XY and Frenet views in this process for the surveyed/road routes.
    if hasattr(c61_app_strategy, "PlotStrategy"):
        from avlite.plugins.p60_visualizer_tk.p66_plot_views import GlobalPlanPlot

        registry = c61_app_strategy.PlotStrategy.registry
        if registry.get("GlobalPlanPlot") is GlobalPlanPlot:
            del registry["GlobalPlanPlot"]
    main()
