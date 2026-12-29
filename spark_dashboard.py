import os
import sys
import re
import time
import argparse
import dearpygui.dearpygui as dpg

def launch_dashboard(log_file):
    # Setup Regex
    log_pattern = re.compile(r"step=\s*(\d+).*?val=([\d\.]+).*?em=([\d\.]+)")
    
    x_data = []
    loss_data = []
    em_data = []
    file_pos = 0
    
    def parse_new_data():
        nonlocal file_pos
        if not os.path.exists(log_file):
            return False
            
        updated = False
        with open(log_file, "r", encoding="utf-8") as f:
            f.seek(file_pos)
            lines = f.readlines()
            if lines:
                file_pos = f.tell()
                for line in lines:
                    match = log_pattern.search(line)
                    if match:
                        x_data.append(float(match.group(1)))
                        loss_data.append(float(match.group(2)))
                        em_data.append(float(match.group(3)))
                        updated = True
        return updated

    # Initial Parse
    parse_new_data()

    # Setup DPG
    dpg.create_context()
    dpg.create_viewport(title=f"Spark Mission Control - {log_file}", width=1200, height=800)
    dpg.setup_dearpygui()

    with dpg.window(label="Telemetry", tag="main_win"):
        with dpg.group(horizontal=True):
            dpg.add_text(f"Monitoring: {log_file}", color=(150, 255, 150))
            status_text = dpg.add_text(" | Waiting for data...", color=(200, 200, 200))
            
        dpg.add_spacer(height=10)
        
        # Loss Plot
        with dpg.plot(label="Validation Loss", height=330, width=-1, tag="loss_plot"):
            dpg.add_plot_legend()
            dpg.add_plot_axis(dpg.mvXAxis, label="Training Steps", tag="loss_x")
            y_axis_loss = dpg.add_plot_axis(dpg.mvYAxis, label="Cross-Entropy Loss", tag="loss_y")
            dpg.add_line_series(x_data, loss_data, label="Validation Loss", parent=y_axis_loss, tag="loss_series")

        dpg.add_spacer(height=10)
        
        # Exact Match Plot
        with dpg.plot(label="Exact Match Accuracy", height=330, width=-1, tag="em_plot"):
            dpg.add_plot_legend()
            dpg.add_plot_axis(dpg.mvXAxis, label="Training Steps", tag="em_x")
            y_axis_em = dpg.add_plot_axis(dpg.mvYAxis, label="Exact Match (%)", tag="em_y")
            dpg.add_line_series(x_data, em_data, label="Accuracy", parent=y_axis_em, tag="em_series")
            dpg.set_axis_limits("em_y", -5.0, 105.0)

    # Setup Themes
    with dpg.theme() as loss_theme:
        with dpg.theme_component(dpg.mvLineSeries):
            dpg.add_theme_color(dpg.mvPlotCol_Line, (255, 76, 76), category=dpg.mvThemeCat_Plots)
            dpg.add_theme_style(dpg.mvPlotStyleVar_LineWeight, 2.0, category=dpg.mvThemeCat_Plots)
    dpg.bind_item_theme("loss_series", loss_theme)

    with dpg.theme() as em_theme:
        with dpg.theme_component(dpg.mvLineSeries):
            dpg.add_theme_color(dpg.mvPlotCol_Line, (0, 229, 255), category=dpg.mvThemeCat_Plots)
            dpg.add_theme_style(dpg.mvPlotStyleVar_LineWeight, 2.0, category=dpg.mvThemeCat_Plots)
    dpg.bind_item_theme("em_series", em_theme)

    dpg.set_primary_window("main_win", True)
    dpg.show_viewport()
    
    if x_data:
        dpg.fit_axis_data("loss_x")
        dpg.fit_axis_data("loss_y")
        dpg.fit_axis_data("em_x")

    last_check_time = time.time()
    
    while dpg.is_dearpygui_running():
        # Check file twice a second
        if time.time() - last_check_time > 0.5:
            last_check_time = time.time()
            if parse_new_data():
                # Data updated, refresh plots
                dpg.set_value("loss_series", [x_data, loss_data])
                dpg.set_value("em_series", [x_data, em_data])
                dpg.fit_axis_data("loss_x")
                dpg.fit_axis_data("loss_y")
                dpg.fit_axis_data("em_x")
                dpg.set_value(status_text, f" | Live (Last Step: {int(x_data[-1]) if x_data else 0})")
        
        dpg.render_dearpygui_frame()

    dpg.destroy_context()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Live GPU Dashboard for SparkAuditor TSV Logs")
    parser.add_argument("log_path", nargs='?', default="run_log.tsv", help="Path to the .tsv file")
    args = parser.parse_args()
    
    print(f"Launching Spark Mission Control for: {args.log_path}")
    launch_dashboard(args.log_path)
